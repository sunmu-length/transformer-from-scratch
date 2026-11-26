# Author: [SunMuzihang] | Student ID: [2260031490]

"""Translation decoding helpers and sacreBLEU evaluation."""

from __future__ import annotations

import math
from typing import Sequence

import sacrebleu
import torch
from torch import Tensor
from tqdm import tqdm

from data.bpe import BPETokenizer
from data.vocab import Vocab

from .adapters import build_adapter
from .beam_search import beam_search


def ids_to_text(
    ids: Sequence[int],
    vocab: Vocab,
    tokenizer: BPETokenizer,
) -> str:
    pieces = [
        vocab.id_to_token(int(token_id))
        for token_id in ids
        if int(token_id)
        not in {vocab.pad_idx, vocab.bos_idx, vocab.eos_idx}
    ]
    return tokenizer.decode_tokens(pieces)


def corpus_bleu(
    hypotheses: Sequence[str],
    references: Sequence[str],
) -> dict[str, float | str]:
    bleu_metric = sacrebleu.BLEU(tokenize="13a", lowercase=False)
    bleu = bleu_metric.corpus_score(
        list(hypotheses),
        [list(references)],
    )
    chrf_metric = sacrebleu.CHRF()
    chrf = chrf_metric.corpus_score(
        list(hypotheses),
        [list(references)],
    )
    return {
        "bleu": float(bleu.score),
        "chrf": float(chrf.score),
        "signature": str(bleu_metric.get_signature()),
        "chrf_signature": str(chrf_metric.get_signature()),
    }


@torch.no_grad()
def evaluate_bleu_dataset(
    model,
    dataset,
    references: Sequence[str],
    vocab: Vocab,
    tokenizer: BPETokenizer,
    device: torch.device,
    beam_size: int = 4,
    alpha: float = 0.6,
    max_len_delta: int = 50,
    max_len_cap: int = 512,
    max_sentences: int | None = None,
) -> tuple[dict[str, float | str], list[str]]:
    """Generate translations for ``dataset`` and compute corpus BLEU."""
    if len(dataset) != len(references):
        raise ValueError(
            "Dataset and references must have the same length; got "
            f"{len(dataset)} and {len(references)}."
        )

    count = len(dataset)
    if max_sentences is not None and max_sentences > 0:
        count = min(count, max_sentences)

    was_training = model.training
    model.eval()
    hypotheses: list[str] = []
    try:
        for index in tqdm(range(count), desc="decode", leave=False):
            src, _ = dataset[index]
            src = src.unsqueeze(0).to(device)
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
            token_ids = beam_search(
                adapter,
                max_len=max_len,
                beam_size=beam_size,
                alpha=alpha,
            )
            hypotheses.append(ids_to_text(token_ids, vocab, tokenizer))
    finally:
        if was_training:
            model.train()

    result = corpus_bleu(hypotheses, references[:count])
    return result, hypotheses


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)
