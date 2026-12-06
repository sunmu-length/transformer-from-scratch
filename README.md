> 贡献者：[SunMuzihang] ([2260031490])

<div align="center">

# Transformer From Scratch

**A from-scratch PyTorch reproduction of “Attention Is All You Need”.**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)

</div>

---

## Overview

This repository is a week-by-week, from-scratch implementation of the original Transformer architecture (Vaswani et al., 2017). Rather than wrapping `torch.nn.Transformer`, every component is written and tested explicitly so the code can be read side by side with the paper.

The project now includes:

- a from-scratch encoder–decoder Transformer,
- a small training pipeline with label smoothing and the Noam learning-rate schedule,
- a synthetic sequence-to-sequence benchmark,
- reproducible ablation scripts, loss curves, and attention visualizations.

## Current Progress

**Week 1 — attention and positional encoding**

- Multi-head attention with scaled dot-product attention
- Padding masks and causal look-ahead masks
- Fixed sinusoidal and learned positional encodings
- Token embeddings scaled by `sqrt(d_model)`

**Week 2 — full Transformer**

- Position-wise feed-forward network
- Post-LN residual connections: `LayerNorm(x + dropout(sublayer(x)))`
- Encoder and decoder stacks
- Automatic causal and padding masks
- Output projection tied to the target embedding
- Forward-pass tests for shapes, causality, padding, gradients, and weight tying

**Week 3 — training pipeline**

- Vocabulary and synthetic reverse/copy dataset
- Label-smoothed cross-entropy
- Noam learning-rate scheduler from the paper
- Checkpoint save/restore
- Minimal CPU training script

**Week 4 — experiments and documentation**

- Token accuracy, exact-match, and evaluation engine
- Multi-head vs single-head ablation
- Sinusoidal vs learned positional-encoding ablation
- Training-loss curves and validation-accuracy plots
- Decoder self-attention and cross-attention heatmaps

**Week 5 — reduced real translation**

- IWSLT2017 De–En data, joint BPE, beam search, sacreBLEU
- Stable Transformer 3-seed full test: 32.25 ± 0.11 BLEU
- GRU + Bahdanau baseline 3-seed: 27.14 ± 0.45 BLEU
- Original-recipe seed instability retained as an ablation

**Week 6 — inference acceleration**

- KV-cache incremental decoding for decoder self-attention and cross-attention
- Cached `decode_step` and cached Transformer adapter
- Batched beam search across sentences
- BLEU unchanged; ~4× decoding speedup on the benchmark

## Project Structure

```text
.
├── model/
│   ├── __init__.py        # Public exports
│   ├── attention.py       # Scaled dot-product & multi-head attention
│   ├── embedding.py       # Token embedding + sinusoidal/learned PE
│   ├── feed_forward.py    # Position-wise feed-forward network
│   ├── layers.py          # Post-LN sublayers, cloning, padding masks
│   ├── encoder.py         # Encoder layer and stack
│   ├── decoder.py         # Decoder layer and stack
│   └── transformer.py     # Full encoder–decoder model
├── data/
│   ├── __init__.py
│   ├── dataset.py         # Toy sequence-to-sequence dataset
│   ├── vocab.py           # Vocabulary and special tokens
│   ├── download.py        # IWSLT2017 / Multi30k downloads
│   ├── text.py            # Normalization and detokenization
│   ├── bpe.py             # Joint subword-nmt BPE wrapper
│   └── parallel.py        # Parallel data, token batching, NPZ caches
├── training/
│   ├── __init__.py
│   ├── checkpoint.py      # Checkpoint save/restore and averaging
│   ├── engine.py          # Toy train/evaluate helpers
│   ├── loss.py            # Label-smoothed cross-entropy
│   ├── metrics.py         # Token accuracy and exact match
│   ├── scheduler.py       # Noam learning-rate schedule
│   └── translation_engine.py  # AMP + accumulation translation loop
├── baseline/
│   └── gru_seq2seq.py     # BiGRU + Bahdanau attention baseline
├── inference/
│   ├── adapters.py        # Transformer/GRU decoder adapters
│   ├── beam_search.py     # Shared beam search
│   └── bleu.py            # Detokenization + sacreBLEU
├── scripts/
│   ├── train.py           # CPU toy training smoke test
│   ├── run_experiments.py # Toy ablations
│   ├── visualize_attention.py
│   ├── prepare_data.py    # Download, parse, BPE, encode
│   ├── train_translation.py
│   ├── evaluate_bleu.py
│   ├── translate.py
│   └── run_translation_experiments.py
├── configs/
│   ├── transformer_iwslt2017.yaml
│   ├── transformer_multi30k.yaml
│   ├── gru_iwslt2017.yaml
│   └── gru_multi30k.yaml
├── tests/
│   ├── test_forward.py
│   ├── test_training.py
│   ├── test_experiments.py
│   ├── test_bpe.py
│   ├── test_parallel_data.py
│   ├── test_beam_search.py
│   ├── test_gru_baseline.py
│   ├── test_translation_engine.py
│   └── test_bleu_eval.py
├── results/               # Generated plots, metrics, and translations
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Environment Setup

```bash
git clone https://github.com/sunmu-length/transformer-from-scratch.git
cd transformer-from-scratch

python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

Requires Python 3.10+ and PyTorch 2.x. The experiments run on CPU.

## Quick Verification

Run the test suite from the repository root:

```bash
python -m pytest -q
```

Expected output:

```text
46 tests collected; 46 passed on a CUDA machine, or 45 passed + 1 skipped on CPU-only
```

Run a short 10-step training smoke test:

```bash
python scripts/train.py --steps 10
```

Expected output is a sequence of finite losses around `3.5`, ending with:

```text
done | steps=10 | mean loss=3.5406 | final loss=3.5070
```

## Reproducing the Experiments

The toy task reverses a random sequence of 3–8 tokens. The reported run uses 2,048 training sequences, 256 validation sequences, 2,000 optimizer steps, batch size 32, and dropout 0.0 on CPU.

```bash
python scripts/run_experiments.py
python scripts/visualize_attention.py
```

The first command writes metrics and plots to `results/`. The second writes `results/attention_heatmap.png`.

## Results

### Ablation

| Config | Heads | Positional encoding | Parameters | Val loss | Token accuracy | Exact match |
|---|---:|---|---:|---:|---:|---:|
| Base | 4 | Sinusoidal | 169,728 | 0.1818 | 98.50% | 91.02% |
| Single-head | 1 | Sinusoidal | 169,728 | 2.6895 | 33.81% | 0.39% |
| Learned PE | 4 | Learned | 171,008 | 0.1252 | 99.64% | 97.66% |

Training uses label smoothing `0.1` and the Noam schedule. The training curves show the label-smoothed training loss; the validation loss in the table is plain cross-entropy.

![Training loss curves](results/loss_curves.png)

![Validation accuracy by configuration](results/ablation_accuracy.png)

### Attention Visualization

The last decoder layer learns the alignment needed for the reverse task. The example maps source tokens `w18 w9 w29` to target tokens `<bos> w29 w9 w18`.

![Decoder self-attention and cross-attention](results/attention_heatmap.png)

## Ablation Notes

- **Multi-head attention matters.** Reducing 4 heads to 1 collapses token accuracy from 98.50% to 33.81% and exact match from 91.02% to 0.39% on this task. A single head has to mix several alignment patterns through one subspace.
- **Learned positional encodings are slightly better here.** They reach 99.64% token accuracy and 97.66% exact match, versus 98.50% and 91.02% for the sinusoidal encoding. This is a small, in-distribution toy task; the sinusoidal encoding remains the default because it follows the paper and can extrapolate to longer sequences.
- These numbers come from a single seed on a synthetic task. They are intended as a reproducible sanity check, not a general claim about Transformer variants.
- BLEU is not meaningful for synthetic `w0…w31` tokens, so token accuracy and exact match are used. BLEU evaluation on a real corpus is left as future work.

## Week 5 — Reduced Real-Translation Reproduction

To go beyond the synthetic benchmark, the repository now includes a deliberately reduced De–En translation pipeline. This is **not** a WMT14 reproduction; it is a course-scale experiment that adds real data, beam search, sacreBLEU, and a non-Transformer baseline.

### Setup

- **Data:** IWSLT2017 De–En, 206,112 train / 888 valid / 8,079 test pairs
- **Tokenization:** joint De+En BPE, 10k types, shared vocabulary
- **Model:** base Transformer, 6+6 layers, `d_model=512`, 8 heads, `d_ff=2048`, dropout 0.1, 49.4M parameters
- **Training:** 24,000 steps, label smoothing 0.1, Adam `(0.9, 0.98, 1e-9)`, bf16, 4,096-token micro-batches, gradient accumulation 4. The paper-style Noam schedule uses warmup 4,000 and factor 1.0; the headline stable run uses warmup 6,000 and factor 0.5.
- **Inference:** beam 4, GNMT length penalty 0.6, max output `min(src_len + 50, 512)`
- **Metric:** sacreBLEU 13a on detokenized text

### Results

| System | Parameters | Valid BLEU (mean ± std) | Full test BLEU (mean ± std) | Per-seed test BLEU |
|---|---:|---:|---:|---|
| Transformer, paper-style lr | 49.4M | 21.61 ± 14.22 | 18.28 ± 12.29 | 31.66 / 15.66 / 7.51 |
| Transformer, stable lr | 49.4M | **38.97 ± 0.36** | **32.25 ± 0.11** | 32.33 / 32.30 / 32.13 |
| GRU + Bahdanau attention | 12.1M | 32.53 ± 0.59 | 27.14 ± 0.45 | 26.81 / 27.65 / 26.95 |

The paper-style recipe (Noam factor 1.0, warmup 4,000) exposed severe seed instability: only seed 42 converged (31.66 test BLEU), while seeds 13 and 2024 underfit (15.66 and 7.51). Lowering the Noam factor to **0.5** and extending warmup to **6,000** stabilized all three seeds:

- stable Transformer: **32.25 ± 0.11** test BLEU, a **+5.12** improvement over the GRU mean (27.14 ± 0.45)
- validation BLEU: **38.97 ± 0.36**, versus 32.53 ± 0.59 for the GRU
- all three stable seeds fall in 32.13–32.33 test BLEU

The original recipe is retained in the table as an **instability ablation**, not as the headline result. The stable recipe is a deliberate deviation from the paper schedule; without it, the three-seed mean is not a meaningful estimate of Transformer quality at this scale.

Strict caveat: the GRU uses the original recipe, while the stabilized Transformer uses the lower-lr/longer-warmup recipe. This is not a perfectly matched architecture comparison; GRU was already stable under the original recipe and was not retrained with the stabilized schedule.

![IWSLT2017 seed stability and GRU baseline](results/translation/iwslt2017/bleu_comparison.png)

The full 8,079-sentence test split is used, with three seeds per system (13 / 42 / 2024). The sacreBLEU signature is:

```text
nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
```

IWSLT2017 is a TED-domain corpus; these BLEU values are **not comparable** to the paper's WMT14 EN-DE 27.3/28.4 results. Training took roughly 1.8–2.4 h per seed on the RTX 5060 Laptop; full test decoding took about 1 h per Transformer seed and 2.5–3 h per GRU seed.

Per-run results are in [summary_all.csv](results/translation/iwslt2017/summary_all.csv); the machine-readable aggregate is [summary_all.json](results/translation/iwslt2017/summary_all.json).

### Reproduction Commands

```bash
# Download, parse, train joint BPE, and cache encoded splits.
python scripts/prepare_data.py --dataset iwslt2017 --bpe-size 10000

# Train the stabilized Transformer (lr_factor=0.5, warmup=6000).
python scripts/train_translation.py \
  --config configs/transformer_iwslt2017_stable.yaml --seed 42 --device cuda

# Evaluate on the full test split.
python scripts/evaluate_bleu.py \
  --config configs/transformer_iwslt2017_stable.yaml \
  --checkpoint checkpoints/iwslt2017/transformer_stable/seed42/avg.pt \
  --split test --max-sentences 0 \
  --output results/translation/iwslt2017/transformer_stable/seed42/test_full \
  --device cuda

# Train the GRU baseline.
python scripts/train_translation.py \
  --config configs/gru_iwslt2017.yaml --seed 42 --device cuda
```

### Week 5 Limitations

- The headline Transformer result uses `lr_factor=0.5` and `warmup=6000`, a deliberate deviation from the paper's Noam schedule. The original recipe is kept as an instability ablation.
- The GRU uses the original recipe, not the stabilized one; the architecture comparison is therefore not perfectly matched. The GRU has fewer parameters (12.1M vs 49.4M).
- Beam search recomputes decoder prefixes instead of using a KV cache; results are correct but slower.
- No WMT14, big model, full Table 3, or constituency parsing is included.

## Roadmap

- [x] **Week 1** — Multi-Head Attention and positional encoding
- [x] **Week 2** — Encoder, Decoder, and the full-model forward pass
- [x] **Week 3** — Training pipeline, data loader, loss, and Noam scheduler
- [x] **Week 4** — Ablation experiments, results, and documentation
- [x] **Week 5** — IWSLT2017 De–En reduced reproduction, sacreBLEU, and a GRU baseline
- [x] **Week 6** — Inference acceleration: KV-cache decoding and batched beam search

## Week 6 — Inference Acceleration (Complete)

The original beam search recomputed the full decoder prefix at every step and decoded one sentence at a time. Week 6 adds incremental KV-cache decoding and batched beam search without changing model quality.

Implemented:

- KV cache for decoder self-attention and encoder–decoder cross-attention.
- Cached `Transformer.decode_step` and a cached Transformer adapter.
- Batched beam search across sentences with per-sentence beams, EOS handling, length penalty, and source padding.
- Regression tests comparing cached logits to full-prefix decoding and batched outputs to cached beam search.

Results on the stable seed-42 checkpoint:

| Decoder | 200 sentences | Relative speed |
|---|---:|---:|
| Original prefix recomputation | 2m 03.7s | 1.00× |
| KV cache, one sentence at a time | 1m 35.0s | 1.30× |
| KV cache + batched beam (16 sentences) | **30.7s** | **4.03×** |

All three modes produce the same BLEU on the 200-sentence subset:

```text
BLEU 36.63 / chrF 61.31
```

Full 8,079-sentence test with batched decoding:

```text
time: 15m 59s
BLEU: 32.2967
chrF: 56.9930
```

The full-test BLEU is identical to the previous decoder, so the speedup does not change model quality. The test suite now has **52 tests**.

## References

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. “Attention Is All You Need.” *NeurIPS*, 2017.

## License

Released under the [MIT License](LICENSE).
