# Author: [SunMuzihang] | Student ID: [2260031490]

"""Evaluate a translation checkpoint with beam search and sacreBLEU.

Example:
    python scripts/evaluate_bleu.py \
        --config configs/transformer_multi30k.yaml \
        --checkpoint checkpoints/multi30k/transformer/seed42/avg.pt \
        --split test --output results/translation/multi30k/transformer/seed42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.bpe import BPETokenizer, load_vocab
from data.parallel import ParallelDataset
from inference.bleu import evaluate_bleu_dataset
from training import load_checkpoint
from training.translation_engine import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--length-penalty", type=float, default=None)
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument(
        "--batch-sentences",
        type=int,
        default=1,
        help="Number of sentences decoded together; >1 uses batched beam search.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    data_dir = Path(config["data"]["path"])
    dataset = ParallelDataset.from_npz(data_dir / f"{args.split}.npz")
    references = (data_dir / f"{args.split}.ref.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if len(references) != len(dataset):
        raise ValueError(
            f"{args.split}.ref.txt and {args.split}.npz disagree: "
            f"{len(references)} vs {len(dataset)}."
        )

    vocab = load_vocab(data_dir / "vocab.json")
    tokenizer = BPETokenizer(data_dir / "bpe.codes")
    model = build_model(config, vocab, device)
    checkpoint = load_checkpoint(args.checkpoint, model, map_location=device)
    print(
        f"loaded {args.checkpoint} (step={checkpoint.get('step', 'unknown')}) | "
        f"model={config['model']['type']} | split={args.split}"
    )

    decoding = config["decoding"]
    beam_size = (
        args.beam_size
        if args.beam_size is not None
        else int(decoding["beam_size"])
    )
    length_penalty = (
        args.length_penalty
        if args.length_penalty is not None
        else float(decoding["length_penalty"])
    )
    result, hypotheses = evaluate_bleu_dataset(
        model,
        dataset,
        references,
        vocab,
        tokenizer,
        device=device,
        beam_size=beam_size,
        alpha=length_penalty,
        max_len_delta=int(decoding["max_len_delta"]),
        max_len_cap=int(decoding["max_len_cap"]),
        max_sentences=args.max_sentences if args.max_sentences > 0 else None,
        use_cache=args.use_cache,
        batch_sentences=args.batch_sentences,
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{args.split}.hyp.txt").write_text(
        "\n".join(hypotheses) + "\n", encoding="utf-8"
    )
    (output_dir / f"{args.split}.ref.txt").write_text(
        "\n".join(references[: len(hypotheses)]) + "\n", encoding="utf-8"
    )
    (output_dir / "bleu.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (output_dir / "sacrebleu_signature.txt").write_text(
        str(result["signature"]) + "\n", encoding="utf-8"
    )

    print(
        f"BLEU={result['bleu']:.2f} | chrF={result['chrf']:.2f} | "
        f"sentences={len(hypotheses)}"
    )
    print(f"results written to {output_dir}")


if __name__ == "__main__":
    main()
