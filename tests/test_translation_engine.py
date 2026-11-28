# Author: [SunMuzihang] | Student ID: [2260031490]

"""Tests for token-batched training, evaluation, and checkpoint averaging."""

from __future__ import annotations

import torch

from data.parallel import ParallelDataset
from inference.adapters import build_adapter
from training import (
    LabelSmoothingCrossEntropy,
    NoamScheduler,
    average_checkpoints,
    save_checkpoint,
)
from training.translation_engine import (
    build_model,
    evaluate_loss,
    make_dataloader,
    train_steps,
)


def tiny_config() -> dict:
    return {
        "data": {"max_len": 32, "max_tokens": 64},
        "model": {
            "type": "transformer",
            "d_model": 16,
            "num_heads": 2,
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "d_ff": 32,
            "dropout": 0.0,
            "share_embeddings": True,
        },
    }


def tiny_dataset() -> ParallelDataset:
    return ParallelDataset(
        src_sequences=[
            [4, 5, 2],
            [6, 7, 2],
            [8, 9, 2],
            [10, 11, 2],
        ],
        tgt_sequences=[
            [1, 4, 5, 2],
            [1, 6, 7, 2],
            [1, 8, 9, 2],
            [1, 10, 11, 2],
        ],
    )


class TinyVocab:
    pad_idx = 0
    bos_idx = 1
    eos_idx = 2
    unk_idx = 3

    def __len__(self) -> int:
        return 20


def test_train_steps_and_evaluation() -> None:
    torch.manual_seed(0)
    config = tiny_config()
    dataset = tiny_dataset()
    vocab = TinyVocab()
    model = build_model(config, vocab, "cpu")
    train_loader = make_dataloader(
        dataset, max_tokens=64, shuffle=True, seed=0, pad_idx=0
    )
    valid_loader = make_dataloader(
        dataset, max_tokens=64, shuffle=False, seed=1, pad_idx=0
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9
    )
    scheduler = NoamScheduler(optimizer, d_model=16, warmup_steps=4)
    criterion = LabelSmoothingCrossEntropy(smoothing=0.1, ignore_index=0)

    updates = list(
        train_steps(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            steps=2,
            device="cpu",
            accumulation=2,
            amp=False,
        )
    )
    assert [step for step, _, _, _ in updates] == [1, 2]
    assert all(loss == loss and loss >= 0 for _, loss, _, _ in updates)
    assert all(grad_norm >= 0 for _, _, _, grad_norm in updates)

    metrics = evaluate_loss(
        model, valid_loader, pad_idx=0, device="cpu", amp=False
    )
    assert set(metrics) == {"loss", "token_accuracy"}
    assert metrics["loss"] >= 0.0
    assert 0.0 <= metrics["token_accuracy"] <= 1.0


def test_average_checkpoints(tmp_path) -> None:
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = NoamScheduler(optimizer, d_model=16, warmup_steps=4)

    paths = []
    with torch.no_grad():
        model.weight.zero_()
        paths.append(
            save_checkpoint(
                tmp_path / "a.pt", model, optimizer, scheduler, step=1
            )
        )
        model.weight.fill_(2.0)
        paths.append(
            save_checkpoint(
                tmp_path / "b.pt", model, optimizer, scheduler, step=2
            )
        )

    averaged = average_checkpoints(paths, tmp_path / "avg.pt")
    checkpoint = torch.load(averaged, map_location="cpu", weights_only=False)
    assert torch.allclose(checkpoint["model"]["weight"], torch.ones(2, 2))


def test_transformer_adapter_returns_vocab_logits() -> None:
    config = tiny_config()
    model = build_model(config, TinyVocab(), "cpu").eval()
    src = torch.tensor([[4, 5, 6]])
    src_len = torch.tensor([3])
    adapter = build_adapter(
        model,
        src,
        src_len,
        pad_idx=0,
        bos_idx=1,
        eos_idx=2,
        vocab_size=20,
    )
    logits = adapter.step(torch.tensor([[1, 7]]))
    assert logits.shape == (1, 20)
    assert torch.isfinite(logits).all()
