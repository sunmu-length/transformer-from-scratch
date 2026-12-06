# Author: [SunMuzihang] | Student ID: [2260031490]

"""Shared beam search for Transformer and GRU adapters."""

from __future__ import annotations

import math
from typing import Protocol

import torch
from torch import Tensor


class DecoderAdapter(Protocol):
    bos_idx: int
    eos_idx: int
    pad_idx: int
    device: torch.device

    def step(self, prefixes: Tensor) -> Tensor:
        """Return next-token logits for a batch of prefixes ``(B, T)``."""


def length_penalty(length: int, alpha: float = 0.6) -> float:
    return ((5.0 + length) / 6.0) ** alpha


@torch.no_grad()
def beam_search(
    adapter: DecoderAdapter,
    max_len: int,
    beam_size: int = 4,
    alpha: float = 0.6,
    min_len: int = 1,
) -> list[int]:
    """Decode one source sentence with beam search.

    Prefixes are recomputed from scratch at every step. This is slower than a
    KV cache but keeps the shared implementation simple and correct.
    """
    if max_len < 1:
        raise ValueError(f"max_len must be positive; got {max_len}.")
    if beam_size < 1:
        raise ValueError(f"beam_size must be positive; got {beam_size}.")

    beams: list[tuple[list[int], float]] = [([adapter.bos_idx], 0.0)]
    completed: list[tuple[float, list[int]]] = []

    for _ in range(max_len):
        if not beams:
            break

        prefixes = torch.tensor(
            [tokens for tokens, _ in beams],
            dtype=torch.long,
            device=adapter.device,
        )
        log_probs = torch.log_softmax(adapter.step(prefixes), dim=-1)
        log_probs[:, adapter.pad_idx] = float("-inf")
        log_probs[:, adapter.bos_idx] = float("-inf")

        candidates: list[tuple[list[int], float, int]] = []
        for beam_index, (tokens, score) in enumerate(beams):
            scores, token_ids = torch.topk(
                log_probs[beam_index], k=beam_size
            )
            for log_prob, token_id in zip(
                scores.tolist(), token_ids.tolist()
            ):
                new_tokens = tokens + [token_id]
                new_score = score + log_prob
                if token_id == adapter.eos_idx:
                    if len(tokens) - 1 >= min_len:
                        completed.append(
                            (
                                new_score
                                / length_penalty(len(new_tokens), alpha),
                                new_tokens,
                            )
                        )
                else:
                    candidates.append((new_tokens, new_score, beam_index))

        candidates.sort(key=lambda item: item[1], reverse=True)
        selected = candidates[:beam_size]
        if selected and hasattr(adapter, "reorder"):
            parent_indices = torch.tensor(
                [parent for _, _, parent in selected],
                dtype=torch.long,
                device=adapter.device,
            )
            adapter.reorder(parent_indices)
        beams = [(tokens, score) for tokens, score, _ in selected]

    if completed:
        _, best_tokens = max(completed, key=lambda item: item[0])
    else:
        normalized = [
            (
                score / length_penalty(len(tokens), alpha),
                tokens,
            )
            for tokens, score in beams
        ]
        _, best_tokens = max(normalized, key=lambda item: item[0])

    return [
        token
        for token in best_tokens
        if token not in (adapter.bos_idx, adapter.eos_idx)
    ]
