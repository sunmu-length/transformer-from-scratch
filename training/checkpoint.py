# Author: [HanShilin] | Student ID: [2260031599]

"""Minimal checkpoint helpers for the training loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
from torch import nn
from torch.optim import Optimizer

from .scheduler import NoamScheduler


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: NoamScheduler,
    step: int,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    """Save model, optimizer, scheduler, and step metadata to ``path``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": int(step),
    }
    if extra is not None:
        checkpoint.update(extra)
    torch.save(checkpoint, destination)
    return destination


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[NoamScheduler] = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore a checkpoint created by :func:`save_checkpoint`.

    Only load checkpoint files from trusted sources: ``torch.load`` is called
    with ``weights_only=False`` so optimizer and scheduler state can be
    restored.
    """
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint


def average_checkpoints(
    paths: list[str | Path],
    output_path: str | Path,
) -> Path:
    """Average the model weights of several trusted checkpoints."""
    if not paths:
        raise ValueError("average_checkpoints() requires at least one path.")

    checkpoints = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in paths
    ]
    keys = checkpoints[0]["model"].keys()
    averaged: dict[str, torch.Tensor] = {}
    for key in keys:
        stacked = torch.stack(
            [checkpoint["model"][key].float() for checkpoint in checkpoints]
        )
        averaged[key] = stacked.mean(dim=0).to(
            checkpoints[0]["model"][key].dtype
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "model": averaged,
        "step": checkpoints[-1].get("step"),
        "averaged_from": [str(path) for path in paths],
    }
    if "extra" in checkpoints[-1]:
        result["extra"] = checkpoints[-1]["extra"]
    torch.save(result, output)
    return output
