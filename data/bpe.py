# Author: [SunMuzihang] | Student ID: [2260031490]

"""Joint BPE tokenization built on top of ``subword-nmt``."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

from subword_nmt.apply_bpe import BPE
from subword_nmt.learn_bpe import learn_bpe

from .text import bpe_detokenize, pretokenize
from .vocab import Vocab


class BPETokenizer:
    """A thin wrapper around a joint ``subword-nmt`` BPE model."""

    def __init__(self, codes_path: str | Path) -> None:
        self.codes_path = Path(codes_path)
        with self.codes_path.open(encoding="utf-8") as handle:
            self._bpe = BPE(handle, separator="@@")

    def encode_tokens(self, tokens: Sequence[str]) -> list[str]:
        if not tokens:
            return []
        return self._bpe.process_line(" ".join(tokens)).split()

    def encode_text(self, text: str) -> list[str]:
        return self.encode_tokens(pretokenize(text))

    def decode_tokens(self, tokens: Iterable[str]) -> str:
        return bpe_detokenize(list(tokens))


def train_bpe(
    sentences: Iterable[str],
    codes_path: str | Path,
    num_symbols: int = 10000,
    min_frequency: int = 2,
) -> Path:
    """Train joint BPE on ``sentences`` and save the merge codes."""
    codes_path = Path(codes_path)
    codes_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, suffix=".txt"
    ) as temporary:
        for sentence in sentences:
            tokens = pretokenize(sentence)
            if tokens:
                temporary.write(" ".join(tokens) + "\n")
        temporary_path = Path(temporary.name)

    try:
        with temporary_path.open(encoding="utf-8") as source:
            with codes_path.open("w", encoding="utf-8") as target:
                learn_bpe(
                    source,
                    target,
                    num_symbols=num_symbols,
                    min_frequency=min_frequency,
                    verbose=False,
                )
    finally:
        temporary_path.unlink(missing_ok=True)
    return codes_path


def build_vocab(
    tokenizer: BPETokenizer,
    sentences: Iterable[str],
) -> Vocab:
    """Build a shared vocabulary from BPE-encoded training sentences."""
    tokens: list[str] = []
    for sentence in sentences:
        tokens.extend(tokenizer.encode_text(sentence))
    return Vocab(tokens=tokens)


def save_vocab(vocab: Vocab, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"itos": vocab.itos}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_vocab(path: str | Path) -> Vocab:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Vocab(tokens=data["itos"])
