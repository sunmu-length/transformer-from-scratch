# Author: [SunMuzihang] | Student ID: [2260031490]

"""Tests for the GRU encoder-decoder baseline."""

from __future__ import annotations

import torch

from baseline.gru_seq2seq import GRUEncoderDecoder
from inference.adapters import GRUAdapter
from inference.beam_search import beam_search


def build_model() -> GRUEncoderDecoder:
    return GRUEncoderDecoder(
        vocab_size=20,
        embed_dim=16,
        hidden_size=16,
        dropout=0.0,
        pad_idx=0,
    )


def test_forward_shapes_and_padding_invariance() -> None:
    torch.manual_seed(0)
    model = build_model().eval()
    src = torch.tensor([[5, 6, 7, 0]])
    src_len = torch.tensor([3])
    tgt_input = torch.tensor([[1, 8, 9]])

    logits = model(src, src_len, tgt_input)
    assert logits.shape == (1, 3, 20)
    assert torch.isfinite(logits).all()

    src_with_extra_padding = torch.tensor([[5, 6, 7, 0, 0]])
    other_logits = model(
        src_with_extra_padding, src_len, tgt_input
    )
    assert torch.allclose(logits, other_logits, atol=1e-6)


def test_attention_weights_and_gradients() -> None:
    torch.manual_seed(0)
    model = build_model()
    encoder_outputs, hidden, mask = model.encode(
        torch.tensor([[5, 6, 7, 0]]), torch.tensor([3])
    )
    _, weights = model._attend(hidden, encoder_outputs, mask)

    assert weights.shape == (1, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1), atol=1e-6)
    assert weights[0, 3].item() == 0.0

    logits = model(
        torch.tensor([[5, 6, 7, 0]]),
        torch.tensor([3]),
        torch.tensor([[1, 8, 9]]),
    )
    logits.sum().backward()
    assert model.embedding.weight.grad is not None
    assert model.encoder.weight_ih_l0.grad is not None


def test_gru_adapter_beam_search_shapes() -> None:
    torch.manual_seed(0)
    model = build_model().eval()
    src = torch.tensor([[5, 6, 7]])
    src_len = torch.tensor([3])
    adapter = GRUAdapter(
        model,
        src,
        src_len,
        pad_idx=0,
        bos_idx=1,
        eos_idx=2,
        vocab_size=20,
    )
    result = beam_search(adapter, max_len=4, beam_size=2)
    assert isinstance(result, list)
    assert all(0 <= token < 20 for token in result)
