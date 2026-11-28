# Author: [SunMuzihang] | Student ID: [2260031490]

"""Token-batched training and evaluation for translation models."""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from data.parallel import TokenBatchSampler, collate_batch
from model import Transformer
from .scheduler import NoamScheduler


def make_dataloader(
    dataset,
    max_tokens: int,
    shuffle: bool,
    seed: int,
    pad_idx: int,
    num_workers: int = 0,
) -> DataLoader:
    sampler = TokenBatchSampler(
        dataset.combined_lengths,
        max_tokens=max_tokens,
        shuffle=shuffle,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=partial(collate_batch, pad_idx=pad_idx),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _forward_logits(
    model: nn.Module,
    src: torch.Tensor,
    src_lengths: torch.Tensor,
    tgt_input: torch.Tensor,
) -> torch.Tensor:
    if getattr(model, "model_type", "transformer") == "gru":
        return model(src, src_lengths, tgt_input)
    return model(src, tgt_input)


def train_steps(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    scheduler: NoamScheduler,
    criterion: nn.Module,
    steps: int,
    device: str | torch.device,
    accumulation: int = 1,
    max_grad_norm: float = 1.0,
    amp: bool = True,
) -> Iterator[tuple[int, float, float, float]]:
    """Yield ``(step, mean_loss, lr, grad_norm)`` after each update."""
    if steps < 1:
        raise ValueError(f"steps must be positive; got {steps}.")
    if accumulation < 1:
        raise ValueError(f"accumulation must be positive; got {accumulation}.")
    if len(loader) == 0:
        raise ValueError("train_steps() received an empty loader.")

    device = torch.device(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    completed_steps = 0
    micro_steps = 0
    running_loss = 0.0

    while completed_steps < steps:
        for src, tgt_input, tgt_output, src_lengths in loader:
            src = src.to(device, non_blocking=True)
            tgt_input = tgt_input.to(device, non_blocking=True)
            tgt_output = tgt_output.to(device, non_blocking=True)
            src_lengths = src_lengths.to(device, non_blocking=True)

            current_lr = float(optimizer.param_groups[0]["lr"])
            with _autocast(device, amp):
                logits = _forward_logits(
                    model, src, src_lengths, tgt_input
                )
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_output.reshape(-1),
                )
            scaled_loss = loss / accumulation
            scaled_loss.backward()
            running_loss += float(loss.item())
            micro_steps += 1

            if micro_steps >= accumulation:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                completed_steps += 1
                yield (
                    completed_steps,
                    running_loss / accumulation,
                    current_lr,
                    float(grad_norm),
                )
                running_loss = 0.0
                micro_steps = 0
                if completed_steps >= steps:
                    break


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    pad_idx: int,
    device: str | torch.device,
    amp: bool = True,
) -> dict[str, float]:
    """Streaming validation loss and token accuracy."""
    if len(loader) == 0:
        raise ValueError("evaluate_loss() received an empty loader.")

    device = torch.device(device)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    try:
        for src, tgt_input, tgt_output, src_lengths in loader:
            src = src.to(device, non_blocking=True)
            tgt_input = tgt_input.to(device, non_blocking=True)
            tgt_output = tgt_output.to(device, non_blocking=True)
            src_lengths = src_lengths.to(device, non_blocking=True)

            with _autocast(device, amp):
                logits = _forward_logits(
                    model, src, src_lengths, tgt_input
                )
            mask = tgt_output.ne(pad_idx)
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt_output.reshape(-1),
                ignore_index=pad_idx,
                reduction="sum",
            )
            predictions = logits.argmax(dim=-1)
            total_loss += float(loss_sum.item())
            total_tokens += int(mask.sum().item())
            total_correct += int(
                (predictions.eq(tgt_output) & mask).sum().item()
            )
    finally:
        if was_training:
            model.train()

    tokens = max(total_tokens, 1)
    return {
        "loss": total_loss / tokens,
        "token_accuracy": total_correct / tokens,
    }


def build_model(config: dict, vocab, device: str | torch.device) -> nn.Module:
    model_config = config["model"]
    model_type = model_config.get("type", "transformer")
    if model_type == "transformer":
        model = Transformer(
            src_vocab_size=len(vocab),
            tgt_vocab_size=len(vocab),
            d_model=model_config.get("d_model", 512),
            num_heads=model_config.get("num_heads", 8),
            num_encoder_layers=model_config.get("num_encoder_layers", 6),
            num_decoder_layers=model_config.get("num_decoder_layers", 6),
            d_ff=model_config.get("d_ff", 2048),
            dropout=model_config.get("dropout", 0.1),
            max_len=config["data"].get("max_len", 512),
            positional_encoding=model_config.get(
                "positional_encoding", "sinusoidal"
            ),
            share_embeddings=model_config.get("share_embeddings", True),
            pad_idx=vocab.pad_idx,
        )
    elif model_type == "gru":
        from baseline.gru_seq2seq import GRUEncoderDecoder

        model = GRUEncoderDecoder(
            vocab_size=len(vocab),
            embed_dim=model_config.get("d_model", 512),
            hidden_size=model_config.get("hidden_size", 512),
            dropout=model_config.get("dropout", 0.1),
            pad_idx=vocab.pad_idx,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type!r}.")
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
