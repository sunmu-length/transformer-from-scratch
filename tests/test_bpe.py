# Author: [SunMuzihang] | Student ID: [2260031490]

"""Tests for the joint BPE wrapper and detokenizer."""

from __future__ import annotations

from data.bpe import BPETokenizer, build_vocab, load_vocab, save_vocab, train_bpe
from data.text import bpe_detokenize


def test_bpe_roundtrip_and_vocab(tmp_path) -> None:
    sentences = [
        "the lower newest",
        "the lower newest",
        "a quicker brown fox",
        "a quicker brown fox",
    ]
    codes = train_bpe(
        sentences,
        tmp_path / "codes.bpe",
        num_symbols=80,
        min_frequency=1,
    )
    tokenizer = BPETokenizer(codes)

    pieces = tokenizer.encode_text("the lower newest")
    assert pieces
    assert isinstance(pieces[0], str)

    vocab = build_vocab(tokenizer, sentences)
    assert vocab.pad_idx == 0
    assert vocab.bos_idx == 1
    assert vocab.eos_idx == 2
    assert vocab.unk_idx == 3
    assert len(vocab) > 4

    vocab_path = save_vocab(vocab, tmp_path / "vocab.json")
    loaded = load_vocab(vocab_path)
    assert loaded.itos == vocab.itos


def test_detokenizer_handles_continuations_and_punctuation() -> None:
    assert bpe_detokenize(["hello@@", "world", "!"]) == "helloworld!"
    assert bpe_detokenize(["<bos>", "a", "test", "<eos>"]) == "a test"
    assert bpe_detokenize(["it@@", "s", "fine", "."]) == "its fine."


def test_bpe_is_deterministic(tmp_path) -> None:
    sentences = ["low lower newest", "low lower newest"]
    first = train_bpe(
        sentences, tmp_path / "a.bpe", num_symbols=50, min_frequency=1
    )
    second = train_bpe(
        sentences, tmp_path / "b.bpe", num_symbols=50, min_frequency=1
    )
    assert first.read_text(encoding="utf-8") == second.read_text(
        encoding="utf-8"
    )
