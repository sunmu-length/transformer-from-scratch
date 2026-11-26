# Author: [SunMuzihang] | Student ID: [2260031490]

"""Parallel text dataset, token-budget batching, and NPZ artifacts."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler


class ParallelDataset(Dataset):
    """In-memory source/target integer sequences."""

    def __init__(
        self,
        src_sequences: Sequence[Sequence[int]],
        tgt_sequences: Sequence[Sequence[int]],
    ) -> None:
        if len(src_sequences) != len(tgt_sequences):
            raise ValueError(
                "Source and target must have the same number of examples; got "
                f"{len(src_sequences)} and {len(tgt_sequences)}."
            )
        self.src_sequences = [list(sequence) for sequence in src_sequences]
        self.tgt_sequences = [list(sequence) for sequence in tgt_sequences]

    def __len__(self) -> int:
        return len(self.src_sequences)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return (
            torch.tensor(self.src_sequences[index], dtype=torch.long),
            torch.tensor(self.tgt_sequences[index], dtype=torch.long),
        )

    @property
    def combined_lengths(self) -> list[int]:
        return [
            len(source) + len(target)
            for source, target in zip(
                self.src_sequences, self.tgt_sequences
            )
        ]

    @classmethod
    def from_npz(cls, path: str | Path) -> "ParallelDataset":
        data = np.load(path)
        # Read each array once. Indexing an NpzFile repeatedly would
        # decompress the whole array on every access.
        src_flat = data["src_flat"]
        src_offsets = data["src_offsets"]
        tgt_flat = data["tgt_flat"]
        tgt_offsets = data["tgt_offsets"]
        src = [
            src_flat[start:end].tolist()
            for start, end in zip(src_offsets[:-1], src_offsets[1:])
        ]
        tgt = [
            tgt_flat[start:end].tolist()
            for start, end in zip(tgt_offsets[:-1], tgt_offsets[1:])
        ]
        return cls(src, tgt)


def collate_batch(
    batch: Sequence[tuple[Tensor, Tensor]],
    pad_idx: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pad a batch and create teacher-forcing inputs and labels."""
    source, target = zip(*batch)
    if any(len(sequence) < 2 for sequence in target):
        raise ValueError("Each target sequence must contain <bos> and <eos>.")
    source_lengths = torch.tensor(
        [len(sequence) for sequence in source], dtype=torch.long
    )
    source = pad_sequence(source, batch_first=True, padding_value=pad_idx)
    target_input = pad_sequence(
        [sequence[:-1] for sequence in target],
        batch_first=True,
        padding_value=pad_idx,
    )
    target_output = pad_sequence(
        [sequence[1:] for sequence in target],
        batch_first=True,
        padding_value=pad_idx,
    )
    return source, target_input, target_output, source_lengths


class TokenBatchSampler(Sampler[list[int]]):
    """Greedily pack examples into batches with a token budget."""

    def __init__(
        self,
        lengths: Sequence[int],
        max_tokens: int = 4096,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be positive; got {max_tokens}.")
        self.lengths = list(lengths)
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._last_len: int | None = None

    def _pack(self, indices: list[int]) -> list[list[int]]:
        batches: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        for index in indices:
            length = self.lengths[index]
            if current and current_tokens + length > self.max_tokens:
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(index)
            current_tokens += length
        if current:
            batches.append(current)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
        indices.sort(key=lambda index: self.lengths[index])
        batches = self._pack(indices)
        if self.shuffle:
            rng.shuffle(batches)
        self.epoch += 1
        self._last_len = len(batches)
        return iter(batches)

    def __len__(self) -> int:
        if self._last_len is not None:
            return self._last_len
        indices = sorted(
            range(len(self.lengths)), key=lambda index: self.lengths[index]
        )
        return len(self._pack(indices))


def _pack_sequences(sequences: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.fromiter(
        (len(sequence) for sequence in sequences),
        dtype=np.int64,
        count=len(sequences),
    )
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lengths)])
    if sequences:
        flat = np.concatenate(
            [np.asarray(sequence, dtype=np.int32) for sequence in sequences]
        )
    else:
        flat = np.empty(0, dtype=np.int32)
    return flat, offsets


def save_parallel_npz(
    path: str | Path,
    src_sequences: Sequence[Sequence[int]],
    tgt_sequences: Sequence[Sequence[int]],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    src_flat, src_offsets = _pack_sequences(src_sequences)
    tgt_flat, tgt_offsets = _pack_sequences(tgt_sequences)
    np.savez_compressed(
        path,
        src_flat=src_flat,
        src_offsets=src_offsets,
        tgt_flat=tgt_flat,
        tgt_offsets=tgt_offsets,
    )
    return path
