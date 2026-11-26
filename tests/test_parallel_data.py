# Author: [SunMuzihang] | Student ID: [2260031490]

"""Tests for parallel data, batching, parsing, and NPZ artifacts."""

from __future__ import annotations

import torch

from data.parallel import (
    ParallelDataset,
    TokenBatchSampler,
    collate_batch,
    save_parallel_npz,
)
from data.text import parse_iwslt_segments, parse_iwslt_train


def test_token_batch_sampler_respects_budget_and_coverage() -> None:
    sampler = TokenBatchSampler(
        lengths=[10, 20, 30, 40],
        max_tokens=50,
        shuffle=False,
        seed=0,
    )
    batches = list(sampler)

    seen = sorted(index for batch in batches for index in batch)
    assert seen == [0, 1, 2, 3]
    for batch in batches:
        assert sum(sampler.lengths[index] for index in batch) <= 50


def test_collate_batch_shifts_targets() -> None:
    dataset = ParallelDataset(
        src_sequences=[[4, 5, 2], [6, 2]],
        tgt_sequences=[[1, 7, 8, 2], [1, 9, 2]],
    )
    src, tgt_input, tgt_output, src_lengths = collate_batch(
        [dataset[0], dataset[1]], pad_idx=0
    )

    assert src.shape == (2, 3)
    assert tgt_input.shape == (2, 3)
    assert tgt_output.shape == (2, 3)
    assert torch.equal(src_lengths, torch.tensor([3, 2]))
    assert torch.equal(tgt_input[0], torch.tensor([1, 7, 8]))
    assert torch.equal(tgt_output[0], torch.tensor([7, 8, 2]))
    assert tgt_input[1, -1].item() == 0


def test_parallel_npz_roundtrip(tmp_path) -> None:
    src = [[4, 5, 2], [6, 2]]
    tgt = [[1, 7, 2], [1, 9, 2]]
    path = save_parallel_npz(tmp_path / "part.npz", src, tgt)
    loaded = ParallelDataset.from_npz(path)

    assert loaded.src_sequences == src
    assert loaded.tgt_sequences == tgt


def test_iwslt_parsers(tmp_path) -> None:
    train_path = tmp_path / "train.de"
    train_path.write_text(
        " <doc docid=\"1\">\n"
        " <url>http://example.com</url>\n"
        " Ein Satz.\n"
        " Noch ein Satz.\n"
        "</doc>\n",
        encoding="utf-8",
    )
    assert parse_iwslt_train(train_path) == ["Ein Satz.", "Noch ein Satz."]

    xml_path = tmp_path / "dev.de.xml"
    xml_path.write_text(
        "<mteval>\n"
        "<seg id=\"1\">  Ein Satz.  </seg>\n"
        "<seg id=\"2\">Noch &amp; ein Satz.</seg>\n"
        "</mteval>\n",
        encoding="utf-8",
    )
    assert parse_iwslt_segments(xml_path) == [
        "Ein Satz.",
        "Noch & ein Satz.",
    ]
