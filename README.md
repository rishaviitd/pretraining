<div align="center">

# STEM-320M · Pretraining a small Llama from scratch

**A 321M-parameter decoder-only language model for maths, code and school science,<br>pretrained from scratch on 14.2B tokens in under 6 hours on 4× H200.**

![params](https://img.shields.io/badge/params-321M-2563eb)
![tokens](https://img.shields.io/badge/tokens-14.2B-16a34a)
![hardware](https://img.shields.io/badge/hardware-4×%20H200-111827)
![time](https://img.shields.io/badge/wall--clock-5.7h-d97706)
![MFU](https://img.shields.io/badge/MFU-47%25-9333ea)
![pytorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

<img src="assets/loss.gif" width="100%" alt="training and validation loss animation">

</div>

## Highlights

| | |
|---|---|
| **Beats GPT-2 Medium** | 44.0 vs 40.8 average on 8 benchmarks, with 10% fewer parameters |
| **Strong at science** | SciQ 77.9 (+11 over GPT-2 Medium), ARC-Easy 57.2 (+14) |
| **Data-efficient** | 84% of SmolLM2-360M's score with 0.35% of its training tokens (14B vs 4T) |
| **Fast** | 739K tokens/s, 47% MFU, 27,000 steps in 5.7 h |
| **From scratch** | Own data pipeline, model code, training loop, evaluation and UI; no training framework |

## Contents

1. [Data](#data)
2. [Architecture](#architecture)
3. [Training](#training)
4. [Results](#results)
5. [What the model writes](#what-the-model-writes)
6. [Reproduce](#reproduce)
7. [Repository layout](#repository-layout)
8. [Roadmap](#roadmap)

## Data

Six open datasets, 24.9B tokens on disk, mixed by sampling weight. Details in [`data.md`](data.md).

<img src="assets/data_mix.png" width="100%" alt="data mix">

| Domain | Source | Filter | Weight | Why |
|---|---|---|---|---|
| Educational web | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | edu score ≥ 4 | 50% | Explanations, science |
| Maths | [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | `finemath-4plus` | 20% | Step-by-step maths |
| Code | [Python-Edu](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | edu score ≥ 4 | 10% | Clean, educational Python |
| Maths → code | [TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM) | question + code, no docstring | 5% | Word problems solved in Python |
| General web | [DCLM](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | one shard | 10% | Everyday English |
| Encyclopedia | [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.en` | 5% | Facts |

Tokenizer: SmolLM2 byte-level BPE (49,152 vocab, digits split one by one). Documents are stored as flat `uint16` token arrays separated by `<|endoftext|>`.

## Architecture

A standard Llama-3-style decoder, written in plain PyTorch in [`scripts/train/model.py`](scripts/train/model.py) (~140 lines).

<img src="assets/architecture.png" width="85%" alt="model architecture">

| Component | Choice |
|---|---|
| Layers / width | 24 layers, d_model 1,024, FFN 2,816 |
| Attention | Grouped-query: 16 query heads, 4 key/value heads, head dim 64, causal SDPA |
| Positions | RoPE, θ = 500,000 |
| Normalisation | RMSNorm, pre-norm |
| MLP | SwiGLU |
| Embeddings | Tied input/output, 49,152 vocab |
| Context | 2,048 tokens |
| Init | N(0, 0.02); residual output projections scaled by 1/√(2·layers) |

## Training

| Setting | Value |
|---|---|
| Batch | 32 seq × 2 grad-accum × 4 GPUs × 2,048 tokens = **524,288 tokens/step** |
| Steps | 27,000 (**14.2B tokens**, ~44 tokens/param) |
| Optimizer | AdamW (β 0.9/0.95, wd 0.1, fused), grad clip 1.0 |
| LR schedule | 700-step warmup to 5e-4, cosine decay to 5e-5 |
| Precision / parallelism | BF16 autocast, `torch.compile`, DDP over 4× H200 |
| Speed | 0.709 s/step · 739K tokens/s · **47.3% MFU** |
| Cost | ~5.7 h wall-clock ≈ 23 H200-hours |

<img src="assets/loss.png" width="100%" alt="final loss curves">

Final loss: train **2.19**, validation **1.96** (mean of 6 domains). Every domain was still improving at the end; structured data (TinyGSM 0.69, Python 1.25) is far more predictable than open web text (DCLM 3.05).

## Results

Zero-shot multiple choice scored by likelihood (`acc_norm`), GSM8K 5-shot. All three models evaluated with the same [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) script ([`scripts/eval/02_eval.sh`](scripts/eval/02_eval.sh)).

<img src="assets/benchmarks.png" width="100%" alt="benchmark comparison">

| Task | Random | GPT-2 Medium (355M) | **STEM-320M (ours)** | SmolLM2-360M |
|---|---|---|---|---|
| SciQ | 25 | 66.9 | **77.9** | 86.6 |
| ARC-Easy | 25 | 43.6 | **57.2** | 68.2 |
| ARC-Challenge | 25 | 25.1 | **29.1** | 37.8 |
| OpenBookQA | 25 | 30.0 | **33.4** | 37.8 |
| HellaSwag | 25 | 39.5 | **36.4** | 56.2 |
| PIQA | 50 | 65.7 | **64.1** | 71.9 |
| WinoGrande | 50 | 53.0 | **51.6** | 58.8 |
| GSM8K | 0 | 2.2 | **2.4** | 3.6 |
| **Average** | | 40.8 | **44.0** | **52.6** |
| Training tokens | | ~30B+ | **14.2B** | 4T |

The STEM-heavy mix pays off on science; the small share of general web text (10%) shows up as weaker common sense (HellaSwag). Full numbers and speed metrics: [`baselines.md`](baselines.md).

## What the model writes

Each token is coloured by the probability the model gave it; the model stops on its own by emitting `<EOS>`:

<img src="assets/decoding.png" width="100%" alt="token-level decoding example">

Same prompts across training (greedy, repetition penalty 1.1; raw outputs in [`assets/decode_examples.json`](assets/decode_examples.json)):

<table>
<tr><th>Prompt</th><th>Step 2,000 (1B tokens)</th><th>Step 27,000 (14.2B tokens)</th></tr>
<tr><td><code>Alan Turing was a British</code></td>
<td>…mathematician and philosopher. He was born in London… <b>In 1905, he became a professor of mathematics at Harvard University.</b></td>
<td>…mathematician and computer scientist who is considered to be one of the most influential mathematicians of all time. He is known for his work on the theory of computation, which laid the foundation for modern computer science.</td></tr>
<tr><td><code>def fibonacci(n):</code></td>
<td><pre>    if n == 0:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-2)</pre><b>wrong base case</b></td>
<td><pre>    if n == 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-2)
print(fibonacci(5))&lt;EOS&gt;</pre></td></tr>
<tr><td><code>The process of photosynthesis</code></td>
<td>…is the process by which plants… convert carbon dioxide into energy. <b>The process of photosynthesis is called photosynthesis. The process of photosynthesis is called photosynthesis…</b></td>
<td>…is a complex one. It involves the absorption of light energy from the sun, which is then used to convert water and carbon dioxide into oxygen and carbohydrates.</td></tr>
</table>

It is a **base model**: it continues documents rather than answering questions, and does not yet know to stop after an answer. That is the job of fine-tuning (next phase).

An interactive playground (per-token probabilities, top-5 alternatives, temperature / top-p / repetition penalty, any checkpoint) ships in [`ui/serve.py`](ui/serve.py).

## Reproduce

```bash
uv venv && source .venv/bin/activate && uv pip install -r requirements.txt

# 1. data (see data.md)
python scripts/download_data/03_download_small.py
python scripts/download_data/04_download_fineweb.py
python scripts/download_data/07_download_python_edu.py
python scripts/tokenize_data/02_tokenize.py

# 2. pretrain (4 GPUs, ~5.7 h)
scripts/train/train.sh --run stem320m_v1 --preset 320m \
  --sources fineweb-edu-score4,finemath,python-edu,tinygsm,dclm,wikipedia \
  --weights 0.5,0.2,0.1,0.05,0.1,0.05 --micro 32 --accum 2 --lr 5e-4 --warmup 700 \
  --steps 27000 --val_every 500 --val_batches 20 --ckpt_every 2000 --max_hours 6

# 3. evaluate
python scripts/eval/01_to_hf.py checkpoints/stem320m_v1/step_027000.pt
scripts/eval/02_eval.sh checkpoints/hf/stem320m_v1_step_027000 stem320m_v1_step_027000
python scripts/eval/03_report.py

# 4. UI: loss dashboard + playground + benchmark report on :18431
python ui/serve.py

# 5. README figures
python scripts/readme/make_assets.py
```

## Repository layout

```
├── scripts/
│   ├── download_data/    checks, filtered downloads, token counts
│   ├── tokenize_data/    SmolLM2 tokenization, TinyGSM formatting
│   ├── train/            model.py (Llama), train.py (DDP loop), train.sh
│   ├── eval/             HF conversion, lm-eval runner, HTML report
│   └── readme/           figure generation for this README
├── ui/                   live loss dashboard, playground server, eval report
├── logs/                 training metrics, eval results
├── assets/               README figures
├── data.md               data sources, filters, token counts
├── architecture.md       Llama 3.2-1B vs Qwen3-1.7B reference configs
├── baselines.md          reference runs for speed and quality comparisons
└── requirements.txt      frozen environment
```

`data/` (~100 GB) and `checkpoints/` (51 GB) are not tracked.

## Roadmap

- [x] Data pipeline, tokenizer study, 24.9B-token STEM corpus
- [x] Llama model + DDP training loop, baseline **B0** (this README)
- [x] Evaluation harness vs GPT-2 Medium and SmolLM2-360M
- [ ] Faster pretraining: Muon optimizer, FP8, QK-norm, fused cross-entropy
- [ ] Scale to 1B parameters
- [ ] Supervised fine-tuning (instruction following, answer-and-stop)
- [ ] Inference engine from scratch (KV cache, batching)

## Acknowledgements

Datasets from Hugging Face (FineWeb-Edu, FineMath, SmolLM-Corpus), TinyGSM, DataComp-LM and Wikimedia. Tokenizer from SmolLM2. Evaluation with EleutherAI's lm-evaluation-harness. Architecture follows Llama 3.
