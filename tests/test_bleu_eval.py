# Author: [SunMuzihang] | Student ID: [2260031490]

"""Tests for sacreBLEU protocol and aggregation."""

from __future__ import annotations

import math

from inference.bleu import corpus_bleu, mean_std


def test_identical_long_sentences_score_100() -> None:
    hypotheses = [
        "the quick brown fox jumps over the lazy dog",
        "a second reasonably long reference sentence for bleu",
    ]
    references = list(hypotheses)
    result = corpus_bleu(hypotheses, references)

    assert math.isclose(result["bleu"], 100.0, abs_tol=1e-6)
    assert "tok:13a" in result["signature"]
    assert "version:" in result["signature"]
    assert result["chrf"] > 0.0


def test_mean_std() -> None:
    mean, std = mean_std([1.0, 2.0, 3.0])
    assert math.isclose(mean, 2.0)
    assert math.isclose(std, 1.0)
    single_mean, single_std = mean_std([5.0])
    assert single_mean == 5.0
    assert single_std == 0.0
