"""Tokenize every raw file -> data/tokenized/<source>/<file>.bin (flat uint16 token ids, EOS after each doc)."""
import json, os, sys, time
os.environ["RAYON_NUM_THREADS"] = "1"  # one core per worker process; parallelism comes from the pool
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import zstandard
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from tinygsm_fmt import tinygsm_text

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw", ROOT / "data/tokenized"
TEXT_COL = {"python-edu": "content"}  # default column is "text"
BATCH = 1000
EOS = "<|endoftext|>"

def docs(path, col):
    if path.suffix == ".zst":
        with zstandard.open(path, "rt") as f:
            batch = []
            for line in f:
                batch.append(json.loads(line)[col])
                if len(batch) == BATCH:
                    yield batch; batch = []
            if batch:
                yield batch
    else:
        if col == "tinygsm":
            for rb in pq.ParquetFile(path).iter_batches(BATCH, columns=["question", "code"]):
                yield [tinygsm_text(**r) for r in rb.to_pylist()]
            return
        for rb in pq.ParquetFile(path).iter_batches(BATCH, columns=[col]):
            yield rb.column(0).to_pylist()

def tokenize_file(path):
    source = path.relative_to(RAW).parts[0]
    out = OUT / source / (path.name.split(".")[0] + ".bin")
    if out.exists():
        return source, out.name, os.path.getsize(out) // 2, 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers>=1.0 only
    eos = tok.token_to_id(EOS)
    t0, n = time.time(), 0
    with open(out.with_suffix(".tmp"), "wb") as f:
        for batch in docs(path, "tinygsm" if source == "tinygsm" else TEXT_COL.get(source, "text")):
            ids = [e.ids + [eos] for e in tok.encode_batch(batch)]
            arr = np.fromiter((i for d in ids for i in d), dtype=np.uint16)
            f.write(arr.tobytes()); n += arr.size
    out.with_suffix(".tmp").rename(out)
    return source, out.name, n, time.time() - t0

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tj = OUT / "tokenizer.json"
    if not tj.exists():
        tj.write_bytes(Path(hf_hub_download("HuggingFaceTB/SmolLM2-1.7B", "tokenizer.json")).read_bytes())
    tok = Tokenizer.from_file(str(tj))
    tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers>=1.0 only
    assert tok.get_vocab_size() < 2**16, "vocab must fit in uint16"
    print(f"vocab={tok.get_vocab_size()} eos_id={tok.token_to_id(EOS)}", flush=True)
    files = sorted((p for p in RAW.rglob("*") if p.suffix in (".parquet", ".zst")), key=lambda p: -p.stat().st_size)
    if "--test" in sys.argv:
        files = [min(files, key=lambda p: p.stat().st_size)]
    counts, t0 = {}, time.time()
    with ProcessPoolExecutor(min(len(files), 200)) as ex:
        for i, (src, name, n, dt) in enumerate(ex.map(tokenize_file, files), 1):
            counts.setdefault(src, {})[name] = n
            print(f"[{i}/{len(files)}] {src}/{name}: {n/1e6:.1f}M tokens in {dt:.0f}s | elapsed {time.time()-t0:.0f}s", flush=True)
    json.dump(counts, open(OUT / "token_counts.json", "w"), indent=1)
    for src, c in counts.items():
        print(f"{src:20s} {len(c):4d} files {sum(c.values())/1e9:6.2f}B tokens")
    print(f"TOTAL {sum(sum(c.values()) for c in counts.values())/1e9:.2f}B tokens")
