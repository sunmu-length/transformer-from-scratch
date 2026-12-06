# Author: [SunMuzihang] | Student ID: [2260031490]

"""Batched beam search for the cached Transformer decoder."""

from __future__ import annotations

import torch
from torch import Tensor

from model.layers import padding_mask

from .beam_search import length_penalty


def _reorder_kv(
    kv: tuple[Tensor, Tensor],
    indices: Tensor,
) -> tuple[Tensor, Tensor]:
    key, value = kv
    return key.index_select(0, indices), value.index_select(0, indices)


def _reorder_past(past: list, indices: Tensor) -> list:
    return [
        (_reorder_kv(self_kv, indices), _reorder_kv(cross_kv, indices))
        for self_kv, cross_kv in past
    ]


@torch.no_grad()
def batched_beam_search(
    model,
    src: Tensor,
    src_lengths: Tensor,
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    beam_size: int = 4,
    alpha: float = 0.6,
    max_len_delta: int = 50,
    max_len_cap: int = 512,
    min_len: int = 1,
) -> list[list[int]]:
    """Decode a batch of source sentences with cached beam search.

    All sentences are kept in one flattened batch ``(N * current_beams)``.
    The first step starts with one beam per sentence and then expands to
    ``beam_size`` beams, matching the per-sentence beam search.
    """
    if beam_size < 1:
        raise ValueError(f"beam_size must be positive; got {beam_size}.")
    if src.size(0) < 1:
        return []

    device = src.device
    n_sentences = src.size(0)
    target_beams = beam_size
    vocab_size = int(model.generator.out_features)

    memory = model.encode(src)
    source_padding = padding_mask(src, pad_idx)
    if source_padding is None:
        source_padding = torch.zeros_like(src, dtype=torch.bool)

    sequences: list[list[list[int]]] = [
        [[bos_idx]] for _ in range(n_sentences)
    ]
    scores = torch.zeros(n_sentences, 1, device=device)
    completed: list[list[tuple[float, list[int]]]] = [
        [] for _ in range(n_sentences)
    ]

    max_len = min(int(src_lengths.max().item()) + max_len_delta, max_len_cap)
    tokens = torch.full(
        (n_sentences, 1), bos_idx, dtype=torch.long, device=device
    )
    past = None

    for step in range(max_len):
        current_beams = len(sequences[0])
        batch = n_sentences * current_beams
        memory_beam = memory.repeat_interleave(current_beams, dim=0)
        source_padding_beam = source_padding.repeat_interleave(
            current_beams, dim=0
        )

        logits, past = model.decode_step(
            tokens,
            memory_beam,
            past_key_values=past,
            memory_key_padding_mask=source_padding_beam,
        )
        logits = logits[:, -1, :]
        log_probs = torch.log_softmax(logits, dim=-1)
        log_probs[:, pad_idx] = float("-inf")
        log_probs[:, bos_idx] = float("-inf")
        log_probs = log_probs.view(
            n_sentences, current_beams, vocab_size
        )

        # First keep the top-k tokens for each beam, then rank candidates
        # per sentence. This mirrors the per-sentence beam search.
        top_log_probs, top_tokens = log_probs.topk(target_beams, dim=-1)
        candidates = scores.unsqueeze(-1) + top_log_probs
        candidates = candidates.reshape(n_sentences, -1)
        flat_parent = torch.arange(
            current_beams * target_beams, device=device
        ) // target_beams
        flat_token = top_tokens.reshape(n_sentences, -1)

        next_tokens = torch.full(
            (n_sentences, target_beams),
            pad_idx,
            dtype=torch.long,
            device=device,
        )
        next_scores = torch.full(
            (n_sentences, target_beams),
            float("-inf"),
            device=device,
        )
        parent_indices = torch.zeros(
            (n_sentences, target_beams), dtype=torch.long, device=device
        )
        new_sequences: list[list[list[int]]] = []

        for sentence_index in range(n_sentences):
            old_sequences = list(sequences[sentence_index])
            sentence_scores = candidates[sentence_index]
            sentence_tokens = flat_token[sentence_index]
            eos_mask = sentence_tokens.eq(eos_idx)

            if step < min_len:
                sentence_scores = sentence_scores.masked_fill(
                    eos_mask, float("-inf")
                )
            else:
                eos_scores = sentence_scores.masked_fill(
                    ~eos_mask, float("-inf")
                )
                top_eos, top_eos_indices = torch.topk(
                    eos_scores, target_beams
                )
                for eos_score, flat_index in zip(
                    top_eos.tolist(), top_eos_indices.tolist()
                ):
                    if eos_score == float("-inf"):
                        continue
                    parent = int(flat_parent[flat_index].item())
                    completed[sentence_index].append(
                        (
                            eos_score
                            / length_penalty(
                                len(old_sequences[parent]) + 1,
                                alpha,
                            ),
                            old_sequences[parent] + [eos_idx],
                        )
                    )
                sentence_scores = sentence_scores.masked_fill(
                    eos_mask, float("-inf")
                )

            top_scores, top_indices = torch.topk(
                sentence_scores, target_beams
            )
            sentence_sequences: list[list[int]] = []
            for beam_index, (score, flat_index) in enumerate(
                zip(top_scores.tolist(), top_indices.tolist())
            ):
                if score == float("-inf"):
                    sentence_sequences.append(old_sequences[0])
                    continue
                parent = int(flat_parent[flat_index].item())
                token = int(sentence_tokens[flat_index].item())
                sequence = old_sequences[parent] + [token]
                sentence_sequences.append(sequence)
                next_tokens[sentence_index, beam_index] = token
                next_scores[sentence_index, beam_index] = score
                parent_indices[sentence_index, beam_index] = parent
            new_sequences.append(sentence_sequences)

        global_indices = (
            torch.arange(n_sentences, device=device).unsqueeze(1)
            * current_beams
            + parent_indices
        ).reshape(-1)
        if past is not None:
            past = _reorder_past(past, global_indices)

        sequences = new_sequences
        tokens = next_tokens.reshape(n_sentences * target_beams, 1)
        scores = next_scores

    results: list[list[int]] = []
    for sentence_index in range(n_sentences):
        if completed[sentence_index]:
            _, best = max(completed[sentence_index], key=lambda item: item[0])
        else:
            normalized = [
                (
                    scores[sentence_index, beam_index].item()
                    / length_penalty(len(sequence), alpha),
                    sequence,
                )
                for beam_index, sequence in enumerate(
                    sequences[sentence_index]
                )
            ]
            _, best = max(normalized, key=lambda item: item[0])
        results.append(
            [
                token
                for token in best
                if token not in (bos_idx, eos_idx)
            ]
        )
    return results
