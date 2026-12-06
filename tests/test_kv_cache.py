# Author: [SunMuzihang] | Student ID: [2260031490]

"""Correctness tests for incremental KV-cache decoding."""

from __future__ import annotations

import torch

from inference.adapters import build_adapter
from inference.batched_beam_search import batched_beam_search
from inference.beam_search import beam_search
from model import Transformer


def build_model(positional_encoding: str = "sinusoidal") -> Transformer:
    torch.manual_seed(0)
    return Transformer(
        src_vocab_size=20,
        tgt_vocab_size=20,
        d_model=16,
        num_heads=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=32,
        dropout=0.0,
        max_len=32,
        positional_encoding=positional_encoding,
        share_embeddings=True,
        pad_idx=0,
    ).eval()


def test_cached_prefill_matches_full_decode() -> None:
    model = build_model()
    src = torch.tensor([[4, 5, 6, 2]])
    tgt = torch.tensor([[1, 7, 8, 9, 2]])

    memory = model.encode(src)
    full_logits = model.generator(model.decode(tgt, memory))
    cached_logits, past = model.decode_step(tgt, memory)

    assert torch.allclose(full_logits, cached_logits, atol=1e-5)
    assert len(past) == len(model.decoder.layers)
    assert past[0][0][0].size(2) == tgt.size(1)


def test_incremental_cached_logits_match_full_decode() -> None:
    model = build_model()
    src = torch.tensor([[4, 5, 6, 2]])
    tgt = torch.tensor([[1, 7, 8, 9, 2]])

    memory = model.encode(src)
    full_logits = model.generator(model.decode(tgt, memory))

    past = None
    pieces = []
    for index in range(tgt.size(1)):
        logits, past = model.decode_step(
            tgt[:, index : index + 1],
            memory,
            past_key_values=past,
        )
        pieces.append(logits)
    cached_logits = torch.cat(pieces, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-5)


def test_embedding_start_pos_matches_full_embedding() -> None:
    tokens = torch.tensor([[1, 7, 8, 9, 2]])
    for positional_encoding in ("sinusoidal", "learned"):
        model = build_model(positional_encoding)
        full = model.tgt_embedding(tokens)
        last = model.tgt_embedding(
            tokens[:, -1:], start_pos=tokens.size(1) - 1
        )
        assert torch.allclose(full[:, -1:], last, atol=1e-6)


def test_cached_beam_search_matches_prefix_recomputation() -> None:
    model = build_model()
    src = torch.tensor([[4, 5, 6, 2]])
    src_len = torch.tensor([4])

    reference_adapter = build_adapter(
        model, src, src_len, pad_idx=0, bos_idx=1, eos_idx=2, vocab_size=20
    )
    cached_adapter = build_adapter(
        model,
        src,
        src_len,
        pad_idx=0,
        bos_idx=1,
        eos_idx=2,
        vocab_size=20,
        use_cache=True,
    )

    reference = beam_search(reference_adapter, max_len=8, beam_size=4)
    cached = beam_search(cached_adapter, max_len=8, beam_size=4)

    assert cached == reference


def test_batched_beam_single_matches_cached_beam() -> None:
    model = build_model()
    src = torch.tensor([[4, 5, 6, 2]])
    src_len = torch.tensor([4])

    adapter = build_adapter(
        model,
        src,
        src_len,
        pad_idx=0,
        bos_idx=1,
        eos_idx=2,
        vocab_size=20,
        use_cache=True,
    )
    cached = beam_search(adapter, max_len=12, beam_size=4)
    batched = batched_beam_search(
        model,
        src,
        src_len,
        pad_idx=0,
        bos_idx=1,
        eos_idx=2,
        beam_size=4,
        max_len_delta=8,
        max_len_cap=32,
    )
    assert batched[0] == cached


def test_batched_beam_search_shapes_and_batch_independence() -> None:
    model = build_model()
    src = torch.tensor([[4, 5, 6, 2], [7, 8, 2, 0]])
    src_lengths = torch.tensor([4, 3])

    batched = batched_beam_search(
        model,
        src,
        src_lengths,
        pad_idx=0,
        bos_idx=1,
        eos_idx=2,
        beam_size=2,
        max_len_delta=8,
        max_len_cap=32,
    )
    assert len(batched) == 2
    assert all(isinstance(tokens, list) for tokens in batched)
    assert all(0 <= token < 20 for tokens in batched for token in tokens)

    single = batched_beam_search(
        model,
        src[:1],
        src_lengths[:1],
        pad_idx=0,
        bos_idx=1,
        eos_idx=2,
        beam_size=2,
        max_len_delta=8,
        max_len_cap=32,
    )
    assert single[0] == batched[0]
