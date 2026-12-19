"""Step 2: FineWeb-Edu file by file: download -> keep int_score >= 4 -> delete raw."""
import os
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO, FOLDER, MIN_SCORE = "HuggingFaceFW/fineweb-edu", "sample/100BT", 4
OUT = Path(__file__).resolve().parents[2] / "data/raw/fineweb-edu-score4"
OUT.mkdir(parents=True, exist_ok=True)

def process(path):
    out = OUT / Path(path).name
    if out.exists():
        return 0
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        t = pq.read_table(hf_hub_download(REPO, path, repo_type="dataset", local_dir=tmp))
        t = t.filter(pc.greater_equal(t["int_score"], MIN_SCORE))
        pq.write_table(t, out)
    tokens = pc.sum(t["token_count"]).as_py()
    print(f"{out.name}: kept {t.num_rows} docs, {tokens/1e9:.2f}B tokens", flush=True)
    return tokens

files = sorted(f.path for f in HfApi().list_repo_tree(REPO, FOLDER, repo_type="dataset") if f.path.endswith(".parquet"))
with ThreadPoolExecutor(8) as ex:
    total = sum(ex.map(process, files))
print(f"done: {total/1e9:.2f}B new tokens kept")
