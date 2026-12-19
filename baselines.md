# Baselines

Reference runs to compare every future pretraining run against, for both **quality** and **speed**.

## B0 · `stem320m_v1` (2026-12-19)

First from-scratch run: plain Llama-3 architecture, AdamW, BF16, DDP.

### Setup

| Item | Value |
|---|---|
| Model | Llama-3 style, 321M params (`--preset 320m`: dim 1024, 24 layers, 16 heads, 4 KV heads, FFN 2816) |
| Tokenizer | SmolLM2 (49,152 vocab) |
| Context | 2,048 tokens |
| Batch | 32 seq × 2 accum × 4 GPUs = 524,288 tokens/step |
| Steps / tokens | 27,000 steps = 14.2B tokens (~44 tokens/param) |
| Optimizer | AdamW (0.9, 0.95), wd 0.1, lr 5e-4, warmup 700, cosine to 5e-5, clip 1.0 |
| Precision / parallelism | BF16 autocast, `torch.compile`, DDP (full model copy per GPU) |
| Hardware | 4× H200 |
| Data mix | FineWeb-Edu 50%, FineMath 20%, Python-Edu 10%, TinyGSM 5%, DCLM 10%, Wikipedia 5% |

```bash
scripts/train/train.sh --run stem320m_v1 --preset 320m \
  --sources fineweb-edu-score4,finemath,python-edu,tinygsm,dclm,wikipedia \
  --weights 0.5,0.2,0.1,0.05,0.1,0.05 --micro 32 --accum 2 --lr 5e-4 --warmup 700 \
  --steps 27000 --val_every 500 --val_batches 20 --ckpt_every 2000 --max_hours 6
```

### Speed

| Metric | Value |
|---|---|
| Step time (median) | 0.709 s/step (≈ 1.41 steps/s) |
| Throughput (median) | 739K tokens/s (≈ 185K tokens/s per GPU) |
| MFU (median, BF16 peak 989 TFLOPS) | 47.3% |
| Pure training time | 27,000 × 0.709 s ≈ 5.3 h |
| Wall-clock incl. compile, val, checkpoints | ≈ 5.7 h |
| GPU-hours | ≈ 23 H200-hours |
| Checkpoint size / total | 3.9 GB each (weights + AdamW), 14 saved = 51 GB |

### Loss

| Step | Val loss (mean of 6 sources) |
|---|---|
| 0 | 10.97 |
| 2,000 | 2.48 |
| 5,000 | 2.25 |
| 10,000 | 2.12 |
| 20,000 | 2.00 |
| **27,000** | **1.96** |

Final train loss (avg of last 200 steps): **2.19**

| Source | Final val loss |
|---|---|
| FineWeb-Edu | 2.535 |
| FineMath | 1.622 |
| Python-Edu | 1.249 |
| TinyGSM | 0.692 |
| DCLM | 3.046 |
| Wikipedia | 2.622 |

### Benchmarks

`lm-evaluation-harness` 0.4.13, zero-shot multiple choice by likelihood (`acc_norm`; WinoGrande uses `acc`), GSM8K 5-shot `flexible-extract`. All three models measured with the same script (`scripts/eval/02_eval.sh`).

| Task | Random | GPT-2 Medium (355M) | **B0 (321M)** | SmolLM2-360M |
|---|---|---|---|---|
| SciQ | 25 | 66.9 | **77.9** | 86.6 |
| ARC-Easy | 25 | 43.6 | **57.2** | 68.2 |
| ARC-Challenge | 25 | 25.1 | **29.1** | 37.8 |
| OpenBookQA | 25 | 30.0 | **33.4** | 37.8 |
| HellaSwag | 25 | 39.5 | **36.4** | 56.2 |
| PIQA | 50 | 65.7 | **64.1** | 71.9 |
| WinoGrande | 50 | 53.0 | **51.6** | 58.8 |
| GSM8K | 0 | 2.2 | **2.4** | 3.6 |
| **Average** | | 40.8 | **44.0** | 52.6 |
| Training tokens | | ~30B+ (WebText) | 14.2B | 4T |

### Takeaways

1. Beats GPT-2 Medium on average (+3.2), driven by science (SciQ +11, ARC-Easy +14).
2. Reaches 84% of SmolLM2-360M's average with 0.35% of its tokens.
3. Weakest on common sense (HellaSwag): only 10% general web (DCLM) in the mix.
4. Base model: completes text, does not answer-and-stop; greedy decoding loops.

### Reproduce evaluation

```bash
python scripts/eval/01_to_hf.py checkpoints/stem320m_v1/step_027000.pt
scripts/eval/02_eval.sh checkpoints/hf/stem320m_v1_step_027000 stem320m_v1_step_027000 1
python scripts/eval/03_report.py   # -> ui/eval.html
```

## How to compare a new run

| Compare | Against B0 |
|---|---|
| Speed | tokens/s, MFU, wall-clock for the same token budget |
| Efficiency | val loss at equal tokens (e.g. step 10,000 = 5.2B tokens → 2.12) |
| Quality | benchmark average (44.0) and per-task scores |
