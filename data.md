# Pretraining Data Mix

Goal: small STEM model (maths, code, science up to class 10), Llama style.
Tokenizer: SmolLM2 (`HuggingFaceTB/SmolLM2-1.7B`), byte-level BPE, 49,152 vocab, digits split.

| # | Source | Hugging Face path | Subset / filter | B0 mix weight | Why |
|---|---|---|---|---|---|
| 1 | FineWeb-Edu | `HuggingFaceFW/fineweb-edu` | `sample-100BT`, `int_score >= 4` | 50% | Educational web text, science |
| 2 | FineMath | `HuggingFaceTB/finemath` | `finemath-4plus` | 20% | Maths reasoning |
| 3 | Python-Edu | `HuggingFaceTB/smollm-corpus` | `python-edu` (edu score >= 4; code from Software Heritage S3) | 10% | Simple, educational Python |
| 4 | TinyGSM | `TinyGSM/TinyGSM` | all; question + code (docstring removed) | 5% | Grade-school maths solved in Python |
| 5 | DCLM | `mlfoundations/dclm-baseline-1.0` | `global-shard_01_of_10/local-shard_0_of_10` | 10% | General English |
| 6 | Wikipedia | `wikimedia/wikipedia` | `20231101.en` | 5% | Facts |

## Data on disk

Base: `/home/jovyan/awaaz-notebook-datavol/training/old-h100-backup/rishav_experiments/gen-ai/training/pretraining`

| Source | Raw path | Files | Tokenized path | Tokens (SmolLM2, exact) |
|---|---|---|---|---|
| FineWeb-Edu | `data/raw/fineweb-edu-score4/` | 104 | `data/tokenized/fineweb-edu-score4/` | 11.15B |
| FineMath | `data/raw/finemath/` | 28 | `data/tokenized/finemath/` | 4.77B |
| Python-Edu | `data/raw/python-edu/` | 154 | `data/tokenized/python-edu/` | 4.04B |
| TinyGSM | `data/raw/tinygsm/` | 17 | `data/tokenized/tinygsm/` | 1.64B |
| DCLM | `data/raw/dclm/` | 19 | `data/tokenized/dclm/` | 2.16B |
| Wikipedia | `data/raw/wikipedia/` | 9 | `data/tokenized/wikipedia/` | 1.18B |
| **Total** | | **331** | | **24.93B** |

Tokenized format: flat `uint16` token ids, `<|endoftext|>` (id 0) after each document. Per-file counts: `data/tokenized/token_counts.json`. Tokenizer: `data/tokenized/tokenizer.json`. The first 5M tokens of each source are held out for validation.

TinyGSM text format (`scripts/tokenize_data/tinygsm_fmt.py`): `question + "\n" + code` with the function docstring removed.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/download_data/03_download_small.py` | FineMath, TinyGSM, DCLM, Wikipedia |
| `scripts/download_data/04_download_fineweb.py` | FineWeb-Edu, filtered file by file (raw deleted) |
| `scripts/download_data/07_download_python_edu.py` | python-edu index (HF) + code from S3 (~2 min, 16 procs) |
| `scripts/tokenize_data/02_tokenize.py` | Tokenize all raw files with SmolLM2 |
