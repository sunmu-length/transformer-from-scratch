# Author: [SunMuzihang] | Student ID: [2260031490]

"""Prepare real De-En translation data, joint BPE, vocab, and NPZ caches.

Example:
    python scripts/prepare_data.py --dataset iwslt2017
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.bpe import BPETokenizer, save_vocab, train_bpe
from data.download import (
    download_iwslt2017,
    download_multi30k,
    sha256_file,
)
from data.parallel import save_parallel_npz
from data.text import (
    parse_iwslt_segments,
    parse_iwslt_train,
    pretokenize,
    read_plain_lines,
)
from data.vocab import Vocab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("iwslt2017", "multi30k", "local"),
        default="iwslt2017",
    )
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--src-lang", type=str, default="de")
    parser.add_argument("--tgt-lang", type=str, default="en")
    parser.add_argument("--bpe-size", type=int, default=10000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-train-len", type=int, default=256)
    parser.add_argument("--max-eval-len", type=int, default=512)
    parser.add_argument("--force-bpe", action="store_true")
    return parser.parse_args()


def load_splits(args: argparse.Namespace) -> dict[str, list[str]]:
    raw_dir = Path(args.raw_dir)
    if args.dataset == "iwslt2017":
        paths = download_iwslt2017(raw_dir)
        train_src = parse_iwslt_train(paths["train_src"])
        train_tgt = parse_iwslt_train(paths["train_tgt"])
        valid_src = parse_iwslt_segments(paths["valid_src"])
        valid_tgt = parse_iwslt_segments(paths["valid_tgt"])
        test_src: list[str] = []
        test_tgt: list[str] = []
        for source_path, target_path in zip(paths["test_src"], paths["test_tgt"]):
            test_src.extend(parse_iwslt_segments(source_path))
            test_tgt.extend(parse_iwslt_segments(target_path))
    elif args.dataset == "multi30k":
        paths = download_multi30k(raw_dir)
        train_src = read_plain_lines(paths["train_de"])
        train_tgt = read_plain_lines(paths["train_en"])
        valid_src = read_plain_lines(paths["valid_de"])
        valid_tgt = read_plain_lines(paths["valid_en"])
        test_src = read_plain_lines(paths["test_de"])
        test_tgt = read_plain_lines(paths["test_en"])
    else:
        base = raw_dir / "local"
        train_src = read_plain_lines(base / f"train.{args.src_lang}")
        train_tgt = read_plain_lines(base / f"train.{args.tgt_lang}")
        valid_src = read_plain_lines(base / f"valid.{args.src_lang}")
        valid_tgt = read_plain_lines(base / f"valid.{args.tgt_lang}")
        test_src = read_plain_lines(base / f"test.{args.src_lang}")
        test_tgt = read_plain_lines(base / f"test.{args.tgt_lang}")

    for split, source, target in (
        ("train", train_src, train_tgt),
        ("valid", valid_src, valid_tgt),
        ("test", test_src, test_tgt),
    ):
        if len(source) != len(target):
            raise ValueError(
                f"{split} source/target length mismatch: "
                f"{len(source)} vs {len(target)}."
            )
        if not source:
            raise ValueError(f"{split} split is empty.")
        print(f"{split}: {len(source):,} pairs")

    return {
        "train_src": train_src,
        "train_tgt": train_tgt,
        "valid_src": valid_src,
        "valid_tgt": valid_tgt,
        "test_src": test_src,
        "test_tgt": test_tgt,
    }


def encode_bpe(
    tokenizer: BPETokenizer,
    sentences: list[str],
    description: str,
) -> list[list[str]]:
    return [
        tokenizer.encode_text(sentence)
        for sentence in tqdm(sentences, desc=description, leave=False)
    ]


def encode_pairs(
    src_sequences: list[list[str]],
    tgt_sequences: list[list[str]],
    vocab: Vocab,
    max_len: int,
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    """Encode aligned pairs and filter them jointly by BPE length."""
    if len(src_sequences) != len(tgt_sequences):
        raise ValueError(
            "Source/target BPE length mismatch: "
            f"{len(src_sequences)} vs {len(tgt_sequences)}."
        )
    src_ids: list[list[int]] = []
    tgt_ids: list[list[int]] = []
    kept: list[int] = []
    for index, (src, tgt) in enumerate(zip(src_sequences, tgt_sequences)):
        if not src or not tgt:
            continue
        if len(src) > max_len or len(tgt) > max_len:
            continue
        src_ids.append(
            [vocab.token_to_id(piece) for piece in src] + [vocab.eos_idx]
        )
        tgt_ids.append(
            [vocab.bos_idx]
            + [vocab.token_to_id(piece) for piece in tgt]
            + [vocab.eos_idx]
        )
        kept.append(index)
    return src_ids, tgt_ids, kept


def write_text_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.bpe_size < 100:
        raise ValueError("bpe_size must be at least 100.")
    if args.max_train_len < 4 or args.max_eval_len < 4:
        raise ValueError("Maximum lengths must be at least 4.")

    output_dir = Path(
        args.output_dir or f"data/processed/{args.dataset}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(args)
    train_src = splits["train_src"]
    train_tgt = splits["train_tgt"]

    codes_path = output_dir / "bpe.codes"
    if args.force_bpe or not codes_path.exists():
        print(f"training joint BPE to {codes_path} ...")
        train_bpe(
            [*train_src, *train_tgt],
            codes_path,
            num_symbols=args.bpe_size,
            min_frequency=args.min_frequency,
        )
    tokenizer = BPETokenizer(codes_path)

    print("encoding training data with BPE ...")
    train_src_bpe = encode_bpe(tokenizer, train_src, "train src")
    train_tgt_bpe = encode_bpe(tokenizer, train_tgt, "train tgt")

    print("building shared vocabulary ...")
    vocab = Vocab(
        tokens=[
            token
            for sequence in [*train_src_bpe, *train_tgt_bpe]
            for token in sequence
        ]
    )
    vocab_path = output_dir / "vocab.json"
    save_vocab(vocab, vocab_path)
    print(f"vocab size: {len(vocab):,}")

    train_src_ids, train_tgt_ids, train_kept = encode_pairs(
        train_src_bpe,
        train_tgt_bpe,
        vocab,
        max_len=args.max_train_len,
    )
    del train_kept  # training pairs do not need their original text

    print("encoding valid/test data ...")
    valid_src_bpe = encode_bpe(tokenizer, splits["valid_src"], "valid src")
    valid_tgt_bpe = encode_bpe(tokenizer, splits["valid_tgt"], "valid tgt")
    test_src_bpe = encode_bpe(tokenizer, splits["test_src"], "test src")
    test_tgt_bpe = encode_bpe(tokenizer, splits["test_tgt"], "test tgt")

    valid_src_ids, valid_tgt_ids, valid_kept = encode_pairs(
        valid_src_bpe,
        valid_tgt_bpe,
        vocab,
        max_len=args.max_eval_len,
    )
    test_src_ids, test_tgt_ids, test_kept = encode_pairs(
        test_src_bpe,
        test_tgt_bpe,
        vocab,
        max_len=args.max_eval_len,
    )

    save_parallel_npz(output_dir / "train.npz", train_src_ids, train_tgt_ids)
    save_parallel_npz(output_dir / "valid.npz", valid_src_ids, valid_tgt_ids)
    save_parallel_npz(output_dir / "test.npz", test_src_ids, test_tgt_ids)

    write_text_lines(
        output_dir / "valid.ref.txt",
        [splits["valid_tgt"][index] for index in valid_kept],
    )
    write_text_lines(
        output_dir / "test.ref.txt",
        [splits["test_tgt"][index] for index in test_kept],
    )
    write_text_lines(
        output_dir / "test.src.txt",
        [splits["test_src"][index] for index in test_kept],
    )

    meta = {
        "dataset": args.dataset,
        "src_lang": args.src_lang,
        "tgt_lang": args.tgt_lang,
        "raw_counts": {
            "train": len(train_src),
            "valid": len(splits["valid_src"]),
            "test": len(splits["test_src"]),
        },
        "counts": {
            "train": len(train_src_ids),
            "valid": len(valid_src_ids),
            "test": len(test_src_ids),
        },
        "dropped": {
            "train": len(train_src) - len(train_src_ids),
            "valid": len(splits["valid_src"]) - len(valid_src_ids),
            "test": len(splits["test_src"]) - len(test_src_ids),
        },
        "bpe_size": args.bpe_size,
        "bpe_codes_sha256": sha256_file(codes_path),
        "vocab_size": len(vocab),
        "vocab_sha256": sha256_file(vocab_path),
        "max_train_len": args.max_train_len,
        "max_eval_len": args.max_eval_len,
        "special_tokens": {
            "pad": vocab.pad_idx,
            "bos": vocab.bos_idx,
            "eos": vocab.eos_idx,
            "unk": vocab.unk_idx,
        },
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nartifacts written to", output_dir.resolve())
    print(json.dumps(meta["counts"], indent=2))
    print("dropped:", meta["dropped"])
    print("vocab:", meta["vocab_size"])


if __name__ == "__main__":
    main()
