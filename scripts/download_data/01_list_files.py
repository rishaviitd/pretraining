"""List files + sizes per dataset subset (metadata only, no download)."""
from huggingface_hub import HfApi

SOURCES = {
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample/100BT/"),
    "dclm": ("mlfoundations/dclm-baseline-1.0", "global-shard_01_of_10/"),
    "starcoder": ("bigcode/starcoderdata", "python/"),
    "finemath": ("HuggingFaceTB/finemath", "finemath-4plus/"),
    "wikipedia": ("wikimedia/wikipedia", "20231101.en/"),
}

api = HfApi()
for name, (repo, prefix) in SOURCES.items():
    try:
        files = [f for f in api.list_repo_tree(repo, path_in_repo=prefix.rstrip("/"), repo_type="dataset", recursive=True) if hasattr(f, "size")]
        gb = sum(f.size for f in files) / 1e9
        print(f"{name:12s} {len(files):6d} files  {gb:9.1f} GB  avg {gb/max(len(files),1):.2f} GB/file")
    except Exception as e:
        print(f"{name:12s} ERROR {type(e).__name__}: {str(e)[:80]}")
