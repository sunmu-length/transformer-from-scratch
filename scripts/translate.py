# Author: [SunMuzihang] | Student ID: [2260031490]

"""Translate a sentence or a file with a trained checkpoint.

Example:
    python scripts/translate.py \
        --config configs/transformer_multi30k.yaml \
        --checkpoint checkpoints/multi30k/transformer/seed42/best.pt \
        --text "Ein Mann steht vor einem Haus."
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.bpe import BPETokenizer, load_vocab
from inference.adapters import build_adapter
from inference.beam_search import beam_search
from inference.bleu import ids_to_text
from training import load_checkpoint
from training.translation_engine import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def translate_sentence(
    model,
    text: str,
    vocab,
    tokenizer,
    device: torch.device,
    beam_size: int,
    length_penalty: float,
    max_len_delta: int,
    max_len_cap: int,
) -> str:
    pieces = tokenizer.encode_text(text)
    ids = [vocab.token_to_id(piece) for piece in pieces] + [vocab.eos_idx]
    src = torch.tensor([ids], dtype=torch.long, device=device)
    src_len = torch.tensor([src.size(1)], dtype=torch.long, device=device)
    adapter = build_adapter(
        model,
        src,
        src_len,
        pad_idx=vocab.pad_idx,
        bos_idx=vocab.bos_idx,
        eos_idx=vocab.eos_idx,
        vocab_size=len(vocab),
    )
    max_len = min(int(src.size(1)) + max_len_delta, max_len_cap)
    output_ids = beam_search(
        adapter,
        max_len=max_len,
        beam_size=beam_size,
        alpha=length_penalty,
    )
    return ids_to_text(output_ids, vocab, tokenizer)


def main() -> None:
    args = parse_args()
    if args.text is None and args.input is None:
        raise ValueError("Provide --text or --input.")

    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    data_dir = Path(config["data"]["path"])
    vocab = load_vocab(data_dir / "vocab.json")
    tokenizer = BPETokenizer(data_dir / "bpe.codes")
    model = build_model(config, vocab, device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    decoding = config["decoding"]
    max_len_delta = int(decoding["max_len_delta"])
    max_len_cap = int(decoding["max_len_cap"])

    if args.text is not None:
        print(
            translate_sentence(
                model,
                args.text,
                vocab,
                tokenizer,
                device,
                args.beam_size,
                args.length_penalty,
                max_len_delta,
                max_len_cap,
            )
        )
        return

    input_path = Path(args.input)
    lines = input_path.read_text(encoding="utf-8").splitlines()
    translations = [
        translate_sentence(
            model,
            line,
            vocab,
            tokenizer,
            device,
            args.beam_size,
            args.length_penalty,
            max_len_delta,
            max_len_cap,
        )
        for line in lines
    ]
    if args.output:
        Path(args.output).write_text(
            "\n".join(translations) + "\n", encoding="utf-8"
        )
    else:
        print("\n".join(translations))


if __name__ == "__main__":
    main()
