"""python-edu: index from HF, code from Software Heritage S3 -> data/raw/python-edu/part_XXXXX.parquet.
Usage: python 07_download_python_edu.py [--test] [--procs 16] [--conc 256]"""
import argparse, asyncio, gzip, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import aiohttp
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parents[2] / "data/raw/python-edu"
REPO, INDEX = "HuggingFaceTB/smollm-corpus", ["python-edu/train-00000-of-00002.parquet", "python-edu/train-00001-of-00002.parquet"]
URL, CHUNK = "https://softwareheritage.s3.amazonaws.com/content/{}", 50_000

async def fetch_all(rows, conc):
    sem = asyncio.Semaphore(conc)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=conc)) as s:
        async def one(r):
            async with sem:
                for attempt in range(4):
                    try:
                        async with s.get(URL.format(r["blob_id"]), timeout=aiohttp.ClientTimeout(total=60)) as resp:
                            if resp.status == 200:
                                return gzip.decompress(await resp.read()).decode("utf-8", "replace")
                            if resp.status == 404:
                                return None
                    except Exception:
                        pass
                    await asyncio.sleep(2 ** attempt)
                return None
        return await asyncio.gather(*(one(r) for r in rows))

def run_chunk(args):
    i, table, conc = args
    out = OUT / f"part_{i:05d}.parquet"
    if out.exists():
        return i, 0, 0, 0.0
    t0 = time.time()
    texts = asyncio.run(fetch_all(table.to_pylist(), conc))
    ok = [t is not None for t in texts]
    table = table.append_column("content", pa.array(texts, pa.string())).filter(pa.array(ok))
    pq.write_table(table, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    return i, table.num_rows, len(ok) - sum(ok), time.time() - t0

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--conc", type=int, default=256)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    index = pa.concat_tables([pq.read_table(hf_hub_download(REPO, f, repo_type="dataset")) for f in INDEX])
    chunks = [(i, index.slice(s, CHUNK), a.conc) for i, s in enumerate(range(0, index.num_rows, CHUNK))]
    if a.test:
        chunks = [(99999, index.slice(0, 10_000), a.conc)]
    t0, done = time.time(), 0
    print(f"{index.num_rows:,} files in {len(chunks)} chunks | procs={a.procs} conc={a.conc}", flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        for i, n, miss, dt in ex.map(run_chunk, chunks):
            done += n
            print(f"part {i:05d}: {n:,} ok, {miss} missing, {dt:.0f}s | total {done:,} files, {done/(time.time()-t0):,.0f} files/s", flush=True)
