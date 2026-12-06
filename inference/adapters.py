# Author: [SunMuzihang] | Student ID: [2260031490]

"""Adapters exposing a common next-token interface for beam search."""

from __future__ import annotations

import torch
from torch import Tensor

from model.attention import causal_mask
from model.layers import padding_mask


class TransformerAdapter:
    def __init__(
        self,
        model,
        src: Tensor,
        src_len: Tensor,
        pad_idx: int,
        bos_idx: int,
        eos_idx: int,
        vocab_size: int,
    ) -> None:
        self.model = model
        self.src = src
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.pad_idx = pad_idx
        self.vocab_size = vocab_size
        self.device = src.device
        self.memory = model.encode(src)
        self.source_padding = padding_mask(src, pad_idx)

    def step(self, prefixes: Tensor) -> Tensor:
        batch = prefixes.size(0)
        memory = self.memory.repeat(batch, 1, 1)
        source_padding = (
            None
            if self.source_padding is None
            else self.source_padding.repeat(batch, 1)
        )
        target_mask = causal_mask(prefixes.size(1), device=self.device)
        hidden = self.model.decode(
            prefixes,
            memory,
            tgt_mask=target_mask,
            memory_key_padding_mask=source_padding,
        )
        return self.model.generator(hidden[:, -1, :])


class CachedTransformerAdapter(TransformerAdapter):
    """Transformer adapter using incremental KV-cache decoding."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.past_key_values = None

    def step(self, prefixes: Tensor) -> Tensor:
        batch = prefixes.size(0)
        memory = self.memory.repeat(batch, 1, 1)
        source_padding = (
            None
            if self.source_padding is None
            else self.source_padding.repeat(batch, 1)
        )
        tokens = prefixes[:, -1:]
        logits, self.past_key_values = self.model.decode_step(
            tokens,
            memory,
            past_key_values=self.past_key_values,
            memory_key_padding_mask=source_padding,
        )
        return logits[:, -1, :]

    def reorder(self, indices: Tensor) -> None:
        if self.past_key_values is None:
            return

        def reorder_kv(kv: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
            key, value = kv
            return (
                key.index_select(0, indices),
                value.index_select(0, indices),
            )

        self.past_key_values = [
            (reorder_kv(self_kv), reorder_kv(cross_kv))
            for self_kv, cross_kv in self.past_key_values
        ]


class GRUAdapter:
    def __init__(
        self,
        model,
        src: Tensor,
        src_len: Tensor,
        pad_idx: int,
        bos_idx: int,
        eos_idx: int,
        vocab_size: int,
    ) -> None:
        self.model = model
        self.src = src
        self.src_len = src_len
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.pad_idx = pad_idx
        self.vocab_size = vocab_size
        self.device = src.device

    def step(self, prefixes: Tensor) -> Tensor:
        batch = prefixes.size(0)
        src = self.src.repeat(batch, 1)
        src_len = self.src_len.repeat(batch)
        logits = self.model(src, src_len, prefixes)
        return logits[:, -1, :]


def build_adapter(
    model,
    src: Tensor,
    src_len: Tensor,
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    vocab_size: int,
    use_cache: bool = False,
):
    if getattr(model, "model_type", "transformer") == "gru":
        if use_cache:
            raise ValueError("KV-cache decoding is only implemented for Transformer.")
        return GRUAdapter(
            model, src, src_len, pad_idx, bos_idx, eos_idx, vocab_size
        )
    adapter_class = (
        CachedTransformerAdapter if use_cache else TransformerAdapter
    )
    return adapter_class(
        model, src, src_len, pad_idx, bos_idx, eos_idx, vocab_size
    )
