# Author: [SunMuzihang] | Student ID: [2260031490]

"""Decoder layer and stack (Vaswani et al., 2017, §3.1)."""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn

from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward
from .layers import SublayerConnection, clones


class DecoderLayer(nn.Module):
    """One decoder layer: masked self-attention, cross-attention, and FFN.

    Each sublayer uses a Post-LN residual connection:
    ``LayerNorm(x + dropout(sublayer(x)))``.

    Args:
        d_model: Model hidden dimension.
        num_heads: Number of attention heads.
        d_ff: Feed-forward hidden dimension.
        dropout: Dropout probability.
        eps: LayerNorm epsilon.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayer = clones(SublayerConnection(d_model, dropout, eps), 3)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Decode ``x`` of shape ``(B, T, d_model)`` against ``memory``.

        Args:
            x: Target hidden states, ``(B, T, d_model)``.
            memory: Encoder outputs, ``(B, S, d_model)``.
            tgt_mask: Optional ``(T, T)`` causal mask; ``True`` = masked.
            tgt_key_padding_mask: Optional ``(B, T)`` target padding mask.
            memory_key_padding_mask: Optional ``(B, S)`` source padding mask.

        Returns:
            Decoder hidden states of shape ``(B, T, d_model)``.
        """
        # 1. Masked self-attention over the target prefix.
        x = self.sublayer[0](
            x,
            lambda h: self.self_attn(
                h,
                h,
                h,
                key_padding_mask=tgt_key_padding_mask,
                attn_mask=tgt_mask,
            )[0],
        )
        # 2. Cross-attention: queries from the decoder, keys/values from memory.
        x = self.sublayer[1](
            x,
            lambda h: self.cross_attn(
                h,
                memory,
                memory,
                key_padding_mask=memory_key_padding_mask,
            )[0],
        )
        # 3. Position-wise feed-forward network.
        return self.sublayer[2](x, self.feed_forward)

    def forward_cached(
        self,
        x: Tensor,
        memory: Tensor,
        past_key_value: Optional[tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]] = None,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]]:
        """Incremental decoder-layer forward with self/cross KV caches."""
        past_self, past_cross = (
            (None, None) if past_key_value is None else past_key_value
        )

        self_output, self_present = self.self_attn.forward_cached(
            x,
            key=x,
            value=x,
            key_padding_mask=tgt_key_padding_mask,
            attn_mask=tgt_mask,
            past_key_value=past_self,
        )
        x = self.sublayer[0].norm(
            x + self.sublayer[0].dropout(self_output)
        )

        cross_output, cross_present = self.cross_attn.forward_cached(
            x,
            key=memory,
            value=memory,
            key_padding_mask=memory_key_padding_mask,
            past_key_value=past_cross,
            is_cross_attention=True,
        )
        x = self.sublayer[1].norm(
            x + self.sublayer[1].dropout(cross_output)
        )
        x = self.sublayer[2](x, self.feed_forward)
        return x, (self_present, cross_present)


class Decoder(nn.Module):
    """A stack of ``num_layers`` identical decoder layers.

    Args:
        num_layers: Number of decoder layers.
        d_model: Model hidden dimension.
        num_heads: Number of attention heads.
        d_ff: Feed-forward hidden dimension.
        dropout: Dropout probability.
        eps: LayerNorm epsilon.
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        layer = DecoderLayer(d_model, num_heads, d_ff, dropout, eps)
        self.layers = clones(layer, num_layers)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply every decoder layer to ``x`` against ``memory``."""
        for layer in self.layers:
            x = layer(
                x,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return x

    def forward_cached(
        self,
        x: Tensor,
        memory: Tensor,
        past_key_values: Optional[list] = None,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, list]:
        """Apply every decoder layer and return per-layer KV caches."""
        if past_key_values is None:
            past_key_values = [None] * len(self.layers)
        if len(past_key_values) != len(self.layers):
            raise ValueError(
                "past_key_values must have one entry per decoder layer; "
                f"got {len(past_key_values)} for {len(self.layers)} layers."
            )

        presents: list = []
        for layer, past in zip(self.layers, past_key_values):
            x, present = layer.forward_cached(
                x,
                memory,
                past_key_value=past,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            presents.append(present)
        return x, presents
