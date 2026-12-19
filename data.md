# Pretraining Data Mix

Target: 1B STEM model (maths, code, science up to class 10), Llama/Qwen style, 20B tokens.
Tokenizer: SmolLM2 (`HuggingFaceTB/SmolLM2-1.7B`), byte-level BPE, 49,152 vocab.

| # | Source | Hugging Face path | Subset / filter | Share | Target tokens | Why |
|---|---|---|---|---|---|---|
| 1 | FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | `sample-100BT`, `int_score >= 4` | 50% | 10.0B | Educational web text, science |
| 2 | FineMath | `HuggingFaceTB/finemath` | `finemath-4plus` | 20% | 4.0B | Maths reasoning |
| 3 | Code | `HuggingFaceTB/smollm-corpus` | `python-edu` (edu score >= 4; code from Software Heritage S3) | 15% | 3.0B | Simple, educational Python |
| 4 | DCLM | `mlfoundations/dclm-baseline-1.0` | `global-shard_01_of_10/local-shard_0_of_10` | 10% | 2.0B | Natural conversational English |
| 5 | Wikipedia | `wikimedia/wikipedia` | `20231101.en` | 5% | 1.0B | Facts |
| | **Total** | | | **100%** | **20.0B** | |

## Data on disk

Base: `/home/jovyan/awaaz-notebook-datavol/training/old-h100-backup/rishav_experiments/gen-ai/training/pretraining`

| Source | Raw path | Files | Tokenized path | Tokens (SmolLM2, exact) | Target |
|---|---|---|---|---|---|
| FineWeb-Edu | `data/raw/fineweb-edu-score4/` | 104 | `data/tokenized/fineweb-edu-score4/` | 11.15B | 10.0B |
| FineMath | `data/raw/finemath/` | 28 | `data/tokenized/finemath/` | 4.77B | 4.0B |
| Code (python-edu) | `data/raw/python-edu/` | 154 | `data/tokenized/python-edu/` | 4.04B | 3.0B |
| DCLM | `data/raw/dclm/` | 19 | `data/tokenized/dclm/` | 2.16B | 2.0B |
| Wikipedia | `data/raw/wikipedia/` | 9 | `data/tokenized/wikipedia/` | 1.18B | 1.0B |
| **Total** | | **314** | | **23.30B** | **20.0B** |

Tokenized format: flat `uint16` token ids, `<|endoftext|>` (id 0) after each document. Per-file counts: `data/tokenized/token_counts.json`. Tokenizer: `data/tokenized/tokenizer.json`.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/download_data/03_download_small.py` | FineMath, DCLM, Wikipedia |
| `scripts/download_data/04_download_fineweb.py` | FineWeb-Edu, filtered file by file (raw deleted) |
| `scripts/download_data/07_download_python_edu.py` | python-edu index (HF) + code from S3 (~2 min, 16 procs) |
| `scripts/tokenize_data/02_tokenize.py` | Tokenize all raw files with SmolLM2 |
