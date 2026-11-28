# Author: [SunMuzihang] | Student ID: [2260031490]

"""Train the from-scratch Transformer or the GRU baseline on real De-En data.

Example:
    python scripts/train_translation.py \
        --config configs/transformer_multi30k.yaml --seed 42 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.bpe import BPETokenizer, load_vocab
from data.parallel import ParallelDataset
from inference.bleu import evaluate_bleu_dataset
from training import (
    LabelSmoothingCrossEntropy,
    NoamScheduler,
    average_checkpoints,
    save_checkpoint,
)
from training.translation_engine import (
    build_model,
    count_parameters,
    evaluate_loss,
    make_dataloader,
    train_steps,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-valid-bleu", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = args.seed if args.seed is not None else 42
    config["training"]["seed"] = seed
    if args.steps is not None:
        config["training"]["steps"] = args.steps
    if args.max_tokens is not None:
        config["data"]["max_tokens"] = args.max_tokens
    if args.no_amp:
        config["training"]["amp"] = False

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    data_dir = Path(config["data"]["path"])
    train_dataset = ParallelDataset.from_npz(data_dir / "train.npz")
    valid_dataset = ParallelDataset.from_npz(data_dir / "valid.npz")
    vocab = load_vocab(data_dir / "vocab.json")
    tokenizer = BPETokenizer(data_dir / "bpe.codes")
    valid_references = (data_dir / "valid.ref.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if len(valid_references) != len(valid_dataset):
        raise ValueError(
            "valid.ref.txt and valid.npz disagree: "
            f"{len(valid_references)} vs {len(valid_dataset)}."
        )

    training = config["training"]
    max_tokens = int(config["data"]["max_tokens"])
    pad_idx = vocab.pad_idx
    train_loader = make_dataloader(
        train_dataset,
        max_tokens=max_tokens,
        shuffle=True,
        seed=seed,
        pad_idx=pad_idx,
        num_workers=int(config["data"].get("num_workers", 0)),
    )
    valid_loader = make_dataloader(
        valid_dataset,
        max_tokens=max_tokens,
        shuffle=False,
        seed=seed + 1,
        pad_idx=pad_idx,
        num_workers=int(config["data"].get("num_workers", 0)),
    )

    model = build_model(config, vocab, device)
    n_parameters = count_parameters(model)
    print(
        f"model={config['model']['type']} | params={n_parameters:,} | "
        f"device={device} | train={len(train_dataset):,} | "
        f"valid={len(valid_dataset):,} | vocab={len(vocab):,}"
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1.0,
        betas=(0.9, 0.98),
        eps=1e-9,
    )
    scheduler = NoamScheduler(
        optimizer,
        d_model=int(config["model"].get("d_model", 512)),
        warmup_steps=int(training["warmup_steps"]),
        factor=float(training.get("lr_factor", 1.0)),
    )
    criterion = LabelSmoothingCrossEntropy(
        smoothing=float(training["label_smoothing"]),
        ignore_index=pad_idx,
    )

    checkpoint_dir = Path(training["checkpoint_dir"]) / f"seed{seed}"
    results_dir = Path(training["results_dir"]) / f"seed{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (results_dir / "model.txt").write_text(
        f"{model}\n\nparameters: {n_parameters}\n", encoding="utf-8"
    )

    total_steps = int(training["steps"])
    eval_every = int(training["eval_every"])
    bleu_every = int(training["bleu_every"])
    save_every = int(training["save_every"])
    keep_last = int(training["keep_last"])
    patience = int(training["early_stop_patience"])
    valid_bleu_sentences = (
        args.max_valid_bleu
        if args.max_valid_bleu is not None
        else int(training["valid_bleu_sentences"])
    )
    decoding = config["decoding"]
    amp = bool(training.get("amp", True))

    log_path = results_dir / "train_log.csv"
    log_file = log_path.open("w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    log_writer.writerow(
        [
            "step",
            "lr",
            "train_loss",
            "grad_norm",
            "val_loss",
            "val_token_accuracy",
            "val_bleu",
            "wall_time",
        ]
    )

    start_time = time.time()
    best_bleu = float("-inf")
    best_step = 0
    stale = 0
    last_checkpoints: list[Path] = []
    completed_steps = 0

    try:
        for step, train_loss, lr, grad_norm in train_steps(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            steps=total_steps,
            device=device,
            accumulation=int(training["accumulation"]),
            max_grad_norm=float(training["grad_clip"]),
            amp=amp,
        ):
            completed_steps = step
            if step == 1 or step % 50 == 0:
                elapsed = max(time.time() - start_time, 1e-6)
                print(
                    f"step {step}/{total_steps} | loss {train_loss:.4f} | "
                    f"grad_norm {grad_norm:.3f} | lr {lr:.6f} | "
                    f"{step / elapsed:.2f} steps/s"
                )

            should_eval = step % eval_every == 0 or step == total_steps
            if not should_eval:
                continue

            metrics = evaluate_loss(
                model,
                valid_loader,
                pad_idx=pad_idx,
                device=device,
                amp=amp,
            )
            print(
                f"  valid loss={metrics['loss']:.4f} | "
                f"token acc={metrics['token_accuracy']:.4f}"
            )

            if step % save_every == 0 or step == total_steps:
                checkpoint_path = save_checkpoint(
                    checkpoint_dir / f"step_{step:06d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    step,
                    extra={
                        "config": config,
                        "seed": seed,
                        "parameters": n_parameters,
                    },
                )
                last_checkpoints.append(checkpoint_path)
                while len(last_checkpoints) > keep_last:
                    old_path = last_checkpoints.pop(0)
                    old_path.unlink(missing_ok=True)

            valid_bleu = None
            if step % bleu_every == 0 or step == total_steps:
                bleu_result, hypotheses = evaluate_bleu_dataset(
                    model,
                    valid_dataset,
                    valid_references,
                    vocab,
                    tokenizer,
                    device=device,
                    beam_size=int(decoding["beam_size"]),
                    alpha=float(decoding["length_penalty"]),
                    max_len_delta=int(decoding["max_len_delta"]),
                    max_len_cap=int(decoding["max_len_cap"]),
                    max_sentences=valid_bleu_sentences,
                )
                valid_bleu = float(bleu_result["bleu"])
                print(
                    f"  valid BLEU={valid_bleu:.2f} | "
                    f"chrF={bleu_result['chrf']:.2f}"
                )
                (results_dir / f"valid_hyp_step{step}.txt").write_text(
                    "\n".join(hypotheses) + "\n", encoding="utf-8"
                )
                if valid_bleu > best_bleu:
                    best_bleu = valid_bleu
                    best_step = step
                    stale = 0
                    save_checkpoint(
                        checkpoint_dir / "best.pt",
                        model,
                        optimizer,
                        scheduler,
                        step,
                        extra={
                            "config": config,
                            "seed": seed,
                            "parameters": n_parameters,
                            "valid_bleu": valid_bleu,
                        },
                    )
                else:
                    stale += 1

            log_writer.writerow(
                [
                    step,
                    f"{lr:.8f}",
                    f"{train_loss:.6f}",
                    f"{grad_norm:.6f}",
                    f"{metrics['loss']:.6f}",
                    f"{metrics['token_accuracy']:.6f}",
                    "" if valid_bleu is None else f"{valid_bleu:.4f}",
                    f"{time.time() - start_time:.2f}",
                ]
            )
            log_file.flush()

            if stale >= patience:
                print(f"early stopping at step {step}.")
                break
    finally:
        log_file.close()

    average_metrics = None
    average_bleu = None
    if last_checkpoints:
        average_path = average_checkpoints(
            last_checkpoints, checkpoint_dir / "avg.pt"
        )
        # Load averaged weights before computing the averaged metrics.
        checkpoint = torch.load(
            average_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model"])
        average_metrics = evaluate_loss(
            model, valid_loader, pad_idx=pad_idx, device=device, amp=amp
        )
        average_bleu_result, average_hypotheses = evaluate_bleu_dataset(
            model,
            valid_dataset,
            valid_references,
            vocab,
            tokenizer,
            device=device,
            beam_size=int(decoding["beam_size"]),
            alpha=float(decoding["length_penalty"]),
            max_len_delta=int(decoding["max_len_delta"]),
            max_len_cap=int(decoding["max_len_cap"]),
            max_sentences=valid_bleu_sentences,
        )
        average_bleu = float(average_bleu_result["bleu"])
        (results_dir / "valid_hyp_avg.txt").write_text(
            "\n".join(average_hypotheses) + "\n", encoding="utf-8"
        )
        print(
            f"averaged checkpoint | valid loss={average_metrics['loss']:.4f} | "
            f"valid BLEU={average_bleu:.2f}"
        )

    summary = {
        "model": config["model"]["type"],
        "seed": seed,
        "parameters": n_parameters,
        "steps_completed": completed_steps,
        "best_valid_bleu": best_bleu if best_bleu != float("-inf") else None,
        "best_step": best_step,
        "average_valid_bleu": average_bleu,
        "average_valid_loss": (
            None if average_metrics is None else average_metrics["loss"]
        ),
        "wall_time_seconds": time.time() - start_time,
        "config": config,
    }
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"summary written to {results_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
