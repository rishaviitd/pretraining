"""Delete files beyond target tokens + 10% per source (uses token_counts.json). --dry to preview."""
import json, shutil, sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data/raw"
TARGET_B = {"fineweb-edu-score4": 10, "finemath": 4, "starcoder-python": 3, "dclm": 2, "wikipedia": 1}
MARGIN, DRY = 1.10, "--dry" in sys.argv

counts = json.load(open(RAW / "token_counts.json"))
for src, target in TARGET_B.items():
    files = sorted((p, t) for p, t in counts.items() if Path(p).relative_to(RAW).parts[0] == src)
    keep, total, drop = 0, 0.0, []
    for p, t in files:
        if total < target * 1e9 * MARGIN:
            total += t; keep += 1
        else:
            drop.append(p)
    print(f"{src:20s} keep {keep:3d} files {total/1e9:5.2f}B | delete {len(drop)} files")
    if not DRY:
        for p in drop:
            Path(p).unlink(); counts.pop(p)
    shutil.rmtree(RAW / src / ".cache", ignore_errors=True) if not DRY else None
if not DRY:
    json.dump(counts, open(RAW / "token_counts.json", "w"), indent=1)
