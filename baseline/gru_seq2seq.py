# Author: [SunMuzihang] | Student ID: [2260031490]

"""GRU encoder-decoder baseline with Bahdanau attention."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class GRUEncoderDecoder(nn.Module):
    """A compact BiGRU encoder + GRU decoder with additive attention.

    The model exposes ``forward(src, src_lengths, tgt_input)`` for teacher
    forcing and ``model_type = "gru"`` so the shared training and decoding
    code can distinguish it from the Transformer.
    """

    model_type = "gru"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        hidden_size: int = 512,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)

        self.encoder = nn.GRU(
            embed_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.init_hidden = nn.Linear(2 * hidden_size, hidden_size)
        self.decoder = nn.GRU(embed_dim, hidden_size, batch_first=True)

        self.attn_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_key = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.attn_value = nn.Linear(hidden_size, 1, bias=False)

        self.combine = nn.Linear(3 * hidden_size, hidden_size)
        self.generator = nn.Linear(hidden_size, vocab_size, bias=False)

        # Share the output projection with the token embedding.
        self.generator.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[self.pad_idx].zero_()

    def encode(
        self,
        src: Tensor,
        src_lengths: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode padded sources into outputs, initial hidden, padding mask."""
        embedded = self.dropout(self.embedding(src))
        lengths = src_lengths.detach().to("cpu")
        packed = pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, final_hidden = self.encoder(packed)
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=src.size(1),
        )
        hidden = torch.tanh(
            self.init_hidden(
                torch.cat([final_hidden[-2], final_hidden[-1]], dim=-1)
            )
        )
        positions = torch.arange(
            src.size(1), device=src.device
        ).unsqueeze(0)
        padding_mask = positions >= src_lengths.to(src.device).unsqueeze(1)
        return encoder_outputs, hidden, padding_mask

    def _attend(
        self,
        hidden: Tensor,
        encoder_outputs: Tensor,
        padding_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        query = self.attn_query(hidden).unsqueeze(1)
        keys = self.attn_key(encoder_outputs)
        scores = self.attn_value(torch.tanh(query + keys)).squeeze(-1)
        scores = scores.masked_fill(padding_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights

    def forward(
        self,
        src: Tensor,
        src_lengths: Tensor,
        tgt_input: Tensor,
    ) -> Tensor:
        """Return teacher-forcing logits of shape ``(B, T, vocab_size)``."""
        encoder_outputs, hidden, padding_mask = self.encode(src, src_lengths)
        embedded = self.dropout(self.embedding(tgt_input))
        decoder_outputs, _ = self.decoder(embedded, hidden.unsqueeze(0))
        logits = []
        for step in range(tgt_input.size(1)):
            step_hidden = decoder_outputs[:, step]
            context, _ = self._attend(
                step_hidden, encoder_outputs, padding_mask
            )
            combined = torch.tanh(
                self.combine(torch.cat([step_hidden, context], dim=-1))
            )
            logits.append(self.generator(self.dropout(combined)))
        if not logits:
            return src.new_zeros(src.size(0), 0, self.vocab_size)
        return torch.stack(logits, dim=1)

    def __repr__(self) -> str:
        return (
            f"GRUEncoderDecoder(vocab={self.vocab_size}, "
            f"embed={self.embed_dim}, hidden={self.hidden_size})"
        )
