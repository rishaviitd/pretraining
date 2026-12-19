"""Pretrain the Llama model on tokenized .bin data with DDP.

Run: torchrun --nproc_per_node 4 scripts/train/train.py --run smoke --steps 50
"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import Config, Llama

ROOT = Path(__file__).resolve().parents[2]
TOK = ROOT / "data/tokenized"
VAL_TOKENS = 5_000_000
PRESETS = {
    "1b": dict(dim=2048, n_layers=16, n_heads=32, n_kv_heads=8, ffn_dim=8192),
    "320m": dict(dim=1024, n_layers=24, n_heads=16, n_kv_heads=4, ffn_dim=2816),
}  # first 5M tokens of each source are held out for validation
H200_BF16_FLOPS = 989e12


class Source:
    """All .bin files of one source as one virtual token array."""

    def __init__(self, name):
        self.name = name
        self.files = [np.memmap(f, dtype=np.uint16, mode="r") for f in sorted((TOK / name).glob("*.bin"))]
        self.ends = np.cumsum([len(f) for f in self.files])

    def read(self, start, n):
        i = int(np.searchsorted(self.ends, start, side="right"))
        off = start - (self.ends[i - 1] if i else 0)
        out = np.asarray(self.files[i][off:off + n])
        while len(out) < n:  # crosses a file boundary
            i += 1
            out = np.concatenate([out, self.files[i][: n - len(out)]])
        return out


class Loader:
    def __init__(self, names, weights, seq, batch, seed):
        self.sources = [Source(n) for n in names]
        self.p = np.array(weights) / sum(weights)
        self.seq, self.batch = seq, batch
        self.rng = np.random.default_rng(seed)

    def _batch(self, pick_source, lo, hi):
        rows = []
        for _ in range(self.batch):
            s = pick_source()
            start = int(self.rng.integers(lo, (hi or s.ends[-1]) - self.seq - 1))
            rows.append(s.read(start, self.seq + 1).astype(np.int64))
        x = torch.from_numpy(np.stack(rows)).pin_memory().cuda(non_blocking=True)
        return x[:, :-1], x[:, 1:]

    def train(self):
        return self._batch(lambda: self.sources[self.rng.choice(len(self.sources), p=self.p)], VAL_TOKENS, None)

    def val(self, src):
        return self._batch(lambda: src, 0, VAL_TOKENS)


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))  # cosine to 10%


@torch.no_grad()
def evaluate(model, loader, a):
    model.eval()
    out = {}
    for src in loader.sources:
        rng_state = loader.rng.bit_generator.state
        loader.rng = np.random.default_rng(1234)  # same val batches every time
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = [model(*loader.val(src))[1].item() for _ in range(a.val_batches)]
        loader.rng.bit_generator.state = rng_state
        out[src.name] = sum(losses) / len(losses)
    model.train()
    return out


@torch.no_grad()
def sample(model, tok, prompt, n=48):
    ids = torch.tensor([tok.encode(prompt).ids], device="cuda")
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nxt = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        if nxt.item() == 0:
            break
    return tok.decode(ids[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--preset", default="1b", choices=list(PRESETS))
    ap.add_argument("--max_hours", type=float, default=1e9)
    ap.add_argument("--sources", default="fineweb-edu-score4,dclm,wikipedia")
    ap.add_argument("--weights", default="0.77,0.15,0.08")
    ap.add_argument("--steps", type=int, default=13_800)   # ~14.5B tokens at ~1M tokens/step
    ap.add_argument("--micro", type=int, default=16)       # sequences per GPU per micro-step
    ap.add_argument("--accum", type=int, default=8)        # 16 x 8 x 2048 x 4 GPUs = 1,048,576 tokens/step
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--val_batches", type=int, default=20)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--no_compile", action="store_true")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    main_proc = rank == 0

    run_dir = ROOT / "logs/train" / a.run
    ckpt_dir = ROOT / "checkpoints" / a.run
    if main_proc:
        run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "args.json").write_text(json.dumps(vars(a), indent=1))
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(TOK / "tokenizer.json"))
        tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers>=1.0 only

    cfg = Config(max_seq_len=a.seq, **PRESETS[a.preset])
    raw = Llama(cfg).cuda()
    n_params = sum(p.numel() for p in raw.parameters())
    model = DDP(torch.compile(raw) if not a.no_compile else raw)

    decay = [p for n, p in raw.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in raw.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    loader = Loader(a.sources.split(","), [float(w) for w in a.weights.split(",")], a.seq, a.micro, seed=rank)
    tokens_per_step = a.micro * a.seq * a.accum * world
    flops_per_token = 6 * n_params + 12 * cfg.n_layers * cfg.dim * a.seq
    prompts = ["The process of photosynthesis", "In mathematics, a prime number", "The capital of France is"]
    metrics = open(run_dir / "metrics.jsonl", "a") if main_proc else None

    if main_proc:
        print(f"params {n_params/1e9:.3f}B | {tokens_per_step:,} tokens/step | {a.steps} steps = {a.steps*tokens_per_step/1e9:.1f}B tokens", flush=True)

    t0 = start = time.time()
    for step in range(a.steps + 1):
        out_of_time = torch.tensor(float(time.time() - start > a.max_hours * 3600), device="cuda")
        dist.all_reduce(out_of_time)
        if out_of_time.item() and step < a.steps:
            a.steps = step
            if main_proc:
                print(f"max_hours reached: stopping at step {step}", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            val = evaluate(raw, loader, a)
            if main_proc:
                rec = {"step": step, "val": val, "val_mean": sum(val.values()) / len(val),
                       "samples": {p: sample(raw, tok, p) for p in prompts}}
                metrics.write(json.dumps(rec) + "\n"); metrics.flush()
                print(f"[val] step {step} | " + " | ".join(f"{k} {v:.3f}" for k, v in val.items()), flush=True)
        if step > 0 and (step % a.ckpt_every == 0 or step == a.steps) and main_proc:
            torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "config": cfg.__dict__},
                       ckpt_dir / f"step_{step:06d}.pt")
        if step == a.steps:
            break

        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for micro in range(a.accum):
            x, y = loader.train()
            model.require_backward_grad_sync = micro == a.accum - 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / a.accum).backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        loss_avg = loss_sum / a.accum
        dist.all_reduce(loss_avg, op=dist.ReduceOp.AVG)
        if main_proc:
            torch.cuda.synchronize()
            dt, t0 = time.time() - t0, time.time()
            tps = tokens_per_step / dt
            mfu = tps * flops_per_token / (H200_BF16_FLOPS * world)
            rec = {"step": step, "loss": loss_avg.item(), "lr": lr, "grad_norm": grad_norm.item(), "tok_s": tps, "mfu": mfu, "dt": dt}
            metrics.write(json.dumps(rec) + "\n"); metrics.flush()
            if step % 10 == 0:
                print(f"step {step} | loss {rec['loss']:.4f} | lr {lr:.2e} | gnorm {rec['grad_norm']:.2f} | "
                      f"{tps/1e3:.0f}K tok/s | MFU {mfu:.1%} | {dt:.2f}s", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
