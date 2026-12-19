"""Step 1: download the first N files of the small sources into data/raw/<name>/."""
import os
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

RAW = Path(__file__).resolve().parents[2] / "data/raw"
SOURCES = {  # name: (repo, folder, n_files)  ~20-30% headroom over target tokens
    "wikipedia": ("wikimedia/wikipedia", "20231101.en", 9),
    "finemath": ("HuggingFaceTB/finemath", "finemath-4plus", 28),
    "tinygsm": ("TinyGSM/TinyGSM", "data", 17),
    "dclm": ("mlfoundations/dclm-baseline-1.0", "global-shard_01_of_10/local-shard_0_of_10", 19),
}

api = HfApi()
for name, (repo, folder, n) in SOURCES.items():
    files = sorted(f.path for f in api.list_repo_tree(repo, folder, repo_type="dataset", recursive=True) if hasattr(f, "size"))[:n]
    print(f"{name}: {len(files)} files -> {RAW / name}", flush=True)
    snapshot_download(repo, repo_type="dataset", allow_patterns=files, local_dir=RAW / name, max_workers=16)
print("done")
