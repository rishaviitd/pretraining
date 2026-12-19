"""Build ui/index.html: 100 random samples per domain from data/raw (text only)."""
import json, random
from pathlib import Path
import pyarrow.parquet as pq
import sys
import zstandard
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/tokenize_data"))
from tinygsm_fmt import tinygsm_text

ROOT = Path(__file__).resolve().parents[1]
RAW, N, MAX_CHARS = ROOT / "data/raw", 100, 4000
DOMAINS = {  # tab name: (folder, text column)
    "FineWeb-Edu": ("fineweb-edu-score4", "text"),
    "FineMath": ("finemath", "text"),
    "Python-Edu": ("python-edu", "content"),
    "TinyGSM": ("tinygsm", "tinygsm"),
    "DCLM": ("dclm", "text"),
    "Wikipedia": ("wikipedia", "text"),
}
random.seed(0)

def sample(folder, col):
    files = sorted(p for p in (RAW / folder).rglob("*") if p.suffix in (".parquet", ".zst"))
    rows = []
    while len(rows) < N * 5:
        f = random.choice(files)
        if f.suffix == ".zst":
            with zstandard.open(f, "rt") as fh:
                rows += [json.loads(l)[col] for _, l in zip(range(N * 5), fh)]
        else:
            pf = pq.ParquetFile(f)
            if col == "tinygsm":
                rows += [tinygsm_text(**r) for r in pf.read_row_group(random.randrange(pf.num_row_groups), columns=["question", "code"]).to_pylist()]
            else:
                rows += pf.read_row_group(random.randrange(pf.num_row_groups), columns=[col]).column(0).to_pylist()
    return [t[:MAX_CHARS] for t in random.sample(rows, N)]

data = {name: sample(*cfg) for name, cfg in DOMAINS.items()}
page = (ROOT / "ui/template.html").read_text().replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
(ROOT / "ui/index.html").write_text(page)
