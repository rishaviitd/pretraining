"""Estimate tokens per file for each source (token_count column if present, else chars / 4)."""
import io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard

RAW = Path(__file__).resolve().parents[2] / "data/raw"

def count(path):
    if path.suffix == ".zst":
        with zstandard.open(path, "rt") as f:
            return str(path), sum(len(json.loads(l)["text"]) for l in f) / 4
    f = pq.ParquetFile(path)
    if "token_count" in f.schema_arrow.names:
        return str(path), pc.sum(f.read(columns=["token_count"])["token_count"]).as_py()
    col = "content" if "content" in f.schema_arrow.names else "text"
    return str(path), pc.sum(pc.utf8_length(f.read(columns=[col])[col])).as_py() / 4

if __name__ == "__main__":
    files = sorted(p for p in RAW.rglob("*") if p.suffix in (".parquet", ".zst") and ".cache" not in p.parts)
    with ProcessPoolExecutor(64) as ex:
        res = dict(ex.map(count, files))
    json.dump(res, open(RAW / "token_counts.json", "w"), indent=1)
    by = {}
    for p, t in res.items():
        by.setdefault(Path(p).relative_to(RAW).parts[0], []).append(t)
    for k, v in by.items():
        print(f"{k:22s} {len(v):4d} files  {sum(v)/1e9:6.2f}B tokens")
