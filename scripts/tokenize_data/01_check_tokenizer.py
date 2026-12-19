"""Characters per token of candidate tokenizers on 1,000 random rows per domain."""
import json, random
from pathlib import Path
import pyarrow.parquet as pq
import zstandard
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

RAW = Path(__file__).resolve().parents[2] / "data/raw"
N = 1000
DOMAINS = {"fineweb-edu-score4": "text", "finemath": "text", "starcoder-python": "content", "dclm": "text", "wikipedia": "text"}
TOKENIZERS = {"SmolLM2 (49K)": "HuggingFaceTB/SmolLM2-1.7B", "Qwen3 (151K)": "Qwen/Qwen3-1.7B", "GPT-2 (50K)": "openai-community/gpt2"}
random.seed(0)

def rows(folder, col):
    f = random.choice(sorted(p for p in (RAW / folder).rglob("*") if p.suffix in (".parquet", ".zst")))
    if f.suffix == ".zst":
        with zstandard.open(f, "rt") as fh:
            return [json.loads(l)[col] for _, l in zip(range(N), fh)]
    return pq.ParquetFile(f).read_row_group(0, columns=[col]).column(col).to_pylist()[:N]

texts = {d: rows(d, c) for d, c in DOMAINS.items()}


def compiled(t):  # tokenizers>=1.0 needs .compile() before encoding
    return t.compile() if hasattr(t, "compile") else t


toks = {n: compiled(Tokenizer.from_file(hf_hub_download(r, "tokenizer.json"))) for n, r in TOKENIZERS.items()}
print("domain".ljust(20) + "".join(f"{n:>16s}" for n in toks))
for d, t in texts.items():
    chars = sum(map(len, t))
    print(f"{d:20s}" + "".join(f"{chars / sum(len(e.ids) for e in tok.encode_batch(t)):16.2f}" for tok in toks.values()))
