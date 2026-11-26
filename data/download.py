# Author: [SunMuzihang] | Student ID: [2260031490]

"""Dataset download and safe extraction helpers."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

IWS2017_URL = (
    "https://huggingface.co/datasets/iwslt2017/resolve/main/"
    "data/2017-01-trnted/texts/de/en/de-en.zip"
)
IWS2017_SIZE = 16_758_320

MULTI30K_BASE = (
    "https://raw.githubusercontent.com/multi30k/dataset/master/"
    "data/task1/raw"
)
MULTI30K_FILES = {
    "train_de": "train.de.gz",
    "train_en": "train.en.gz",
    "valid_de": "val.de.gz",
    "valid_en": "val.en.gz",
    "test_de": "test_2016_flickr.de.gz",
    "test_en": "test_2016_flickr.en.gz",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    destination: str | Path,
    expected_size: Optional[int] = None,
    retries: int = 3,
    timeout: int = 120,
) -> Path:
    """Download ``url`` to ``destination`` with retries and size checking."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        if expected_size is None or destination.stat().st_size == expected_size:
            return destination

    part = destination.with_name(destination.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "transformer-from-scratch/1.0"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with part.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            size = part.stat().st_size
            if expected_size is not None and size != expected_size:
                raise RuntimeError(
                    f"Expected {expected_size} bytes from {url}, got {size}."
                )
            part.replace(destination)
            return destination
        except Exception:
            part.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(2**attempt)

    raise RuntimeError(f"Failed to download {url}.")


def safe_extract_zip(archive: str | Path, destination: str | Path) -> Path:
    """Extract a zip file while rejecting path traversal entries."""
    archive = Path(archive)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise RuntimeError(
                    f"Unsafe zip entry {member.filename!r} in {archive}."
                )
        zip_file.extractall(destination)
    return destination


def download_iwslt2017(raw_dir: str | Path = "data/raw") -> dict[str, object]:
    """Download and extract IWSLT2017 De-En; return source file paths."""
    raw_dir = Path(raw_dir)
    base = raw_dir / "iwslt2017"
    archive = base / "de-en.zip"
    download_file(IWS2017_URL, archive, expected_size=IWS2017_SIZE)
    data_dir = base / "de-en"
    if not data_dir.exists():
        safe_extract_zip(archive, base)

    def path(name: str) -> Path:
        result = data_dir / name
        if not result.exists():
            raise FileNotFoundError(result)
        return result

    test_years = range(2010, 2016)
    return {
        "train_src": path("train.tags.de-en.de"),
        "train_tgt": path("train.tags.de-en.en"),
        "valid_src": path("IWSLT17.TED.dev2010.de-en.de.xml"),
        "valid_tgt": path("IWSLT17.TED.dev2010.de-en.en.xml"),
        "test_src": [
            path(f"IWSLT17.TED.tst{year}.de-en.de.xml") for year in test_years
        ],
        "test_tgt": [
            path(f"IWSLT17.TED.tst{year}.de-en.en.xml") for year in test_years
        ],
    }


def download_multi30k(raw_dir: str | Path = "data/raw") -> dict[str, Path]:
    """Download Multi30k task1 and decompress it to plain UTF-8 files."""
    raw_dir = Path(raw_dir)
    base = raw_dir / "multi30k"
    base.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for key, filename in MULTI30K_FILES.items():
        compressed = base / filename
        download_file(f"{MULTI30K_BASE}/{filename}", compressed)
        plain = base / filename[:-3]
        if not plain.exists():
            with gzip.open(compressed, "rb") as source:
                with plain.open("wb") as target:
                    shutil.copyfileobj(source, target)
        result[key] = plain
    return result
