# Author: [SunMuzihang] | Student ID: [2260031490]

"""Tests for the shared beam search."""

from __future__ import annotations

import torch

from inference.beam_search import beam_search


class ToyAdapter:
    bos_idx = 1
    eos_idx = 2
    pad_idx = 0
    device = torch.device("cpu")

    def step(self, prefixes: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(prefixes.size(0), 5)
        for index, prefix in enumerate(prefixes.tolist()):
            last = prefix[-1]
            if last == self.bos_idx:
                logits[index, 3] = 10.0
            elif last == 3:
                logits[index, 4] = 10.0
            elif last == 4:
                logits[index, self.eos_idx] = 10.0
            else:
                logits[index, self.eos_idx] = 10.0
        return logits


def test_greedy_and_beam_find_expected_sequence() -> None:
    adapter = ToyAdapter()
    greedy = beam_search(adapter, max_len=6, beam_size=1)
    beam = beam_search(adapter, max_len=6, beam_size=4)

    assert greedy == [3, 4]
    assert beam == [3, 4]


def test_max_length_stops_generation() -> None:
    class LoopAdapter(ToyAdapter):
        def step(self, prefixes: torch.Tensor) -> torch.Tensor:
            logits = torch.zeros(prefixes.size(0), 5)
            logits[:, 3] = 10.0
            logits[:, self.eos_idx] = -100.0
            return logits

    result = beam_search(LoopAdapter(), max_len=3, beam_size=2)
    assert len(result) == 3
    assert all(token == 3 for token in result)
