# Author: [SunMuzihang] | Student ID: [2260031490]

"""Text normalization, IWSLT parsing, and BPE detokenization."""

from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path

SEGMENT_RE = re.compile(r"<seg\b[^>]*>(.*?)</seg>", re.DOTALL | re.IGNORECASE)
WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize entities, Unicode, and whitespace."""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def pretokenize(text: str) -> list[str]:
    """Split normalized text into words and punctuation for BPE."""
    return WORD_RE.findall(normalize_text(text))


def parse_iwslt_train(path: str | Path) -> list[str]:
    """Parse the line-oriented IWSLT training transcript files."""
    lines: list[str] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("<"):
                continue
            normalized = normalize_text(stripped)
            if normalized:
                lines.append(normalized)
    return lines


def parse_iwslt_segments(path: str | Path) -> list[str]:
    """Extract all ``<seg>`` text units from an IWSLT XML file."""
    lines: list[str] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            for segment in SEGMENT_RE.findall(line):
                normalized = normalize_text(segment)
                if normalized:
                    lines.append(normalized)
    return lines


def read_plain_lines(path: str | Path) -> list[str]:
    """Read one normalized sentence per line."""
    lines: list[str] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            normalized = normalize_text(line)
            if normalized:
                lines.append(normalized)
    return lines


def bpe_detokenize(tokens: list[str]) -> str:
    """Join BPE pieces back into readable text.

    ``subword-nmt`` marks non-final pieces with ``@@``. The function also
    accepts ``</w>`` markers so artifacts from other BPE tools remain usable.
    """
    pieces = [
        token
        for token in tokens
        if token not in {"<pad>", "<bos>", "<eos>"}
    ]
    text = " ".join(pieces)
    text = text.replace("@@ ", "").replace("@@", "")
    text = text.replace("</w>", "")
    text = re.sub(r"\s+([,.;:!?%\)\]\}»”’])", r"\1", text)
    text = re.sub(r"([\(\[\{«“‘])\s+", r"\1", text)
    return " ".join(text.split())
