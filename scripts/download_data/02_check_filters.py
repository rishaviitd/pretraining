"""Check filter columns + keep-rate on one row group per source (in memory, nothing saved)."""
import time
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
CHECKS = {
    "fineweb-edu": ("datasets/HuggingFaceFW/fineweb-edu/sample/100BT/000_00000.parquet", "int_score", lambda v: v >= 4),
    "finemath": ("datasets/HuggingFaceTB/finemath/finemath-4plus/train-00000-of-00064.parquet", None, None),
    "wikipedia": ("datasets/wikimedia/wikipedia/20231101.en/train-00000-of-00041.parquet", "text", lambda v: len(v) >= 500),
}
for name, (path, col, keep) in CHECKS.items():
    try:
        f = pq.ParquetFile(fs.open(path))
        print(f"{name}: columns={f.schema_arrow.names}, rows={f.metadata.num_rows}, row_groups={f.num_row_groups}")
        if col:
            t = time.time(); vals = f.read_row_group(0, columns=[col]).column(col).to_pylist()
            kept = sum(map(keep, vals)) / len(vals)
            print(f"  filter {col}: keep {kept:.0%} of {len(vals)} rows, read+filter {time.time()-t:.1f}s")
    except Exception as e:
        print(f"{name}: ERROR {type(e).__name__}: {str(e)[:100]}")
