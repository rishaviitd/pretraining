"""Build the README graphics from real logs, checkpoints and eval results.

usage: CUDA_VISIBLE_DEVICES=1 python scripts/readme/make_assets.py
writes: assets/{data_mix.png, loss.gif, loss.png, architecture.png, benchmarks.png, decoding.png, decode_examples.json}
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
from model import Config, Llama

OUT = ROOT / "assets"
RUN, TOK_PER_STEP = "stem320m_v1", 524_288
DOMAINS = [  # key, label, colour, mix weight
    ("fineweb-edu-score4", "FineWeb-Edu", "#2563eb", 0.50),
    ("finemath", "FineMath", "#dc2626", 0.20),
    ("python-edu", "Python-Edu", "#16a34a", 0.10),
    ("tinygsm", "TinyGSM", "#d97706", 0.05),
    ("dclm", "DCLM", "#9333ea", 0.10),
    ("wikipedia", "Wikipedia", "#0891b2", 0.05),
]
MODELS = [  # eval dir, label, colour
    ("gpt2_medium_355m", "GPT-2 Medium (355M)", "#9ca3af"),
    ("stem320m_v1_step_027000", "Ours · B0 (321M)", "#2563eb"),
    ("smollm2_360m", "SmolLM2-360M", "#f59e0b"),
]
TASKS = [  # task, metric, label, random
    ("sciq", "acc_norm,none", "SciQ", 25), ("arc_easy", "acc_norm,none", "ARC-Easy", 25),
    ("arc_challenge", "acc_norm,none", "ARC-Challenge", 25), ("openbookqa", "acc_norm,none", "OpenBookQA", 25),
    ("hellaswag", "acc_norm,none", "HellaSwag", 25), ("piqa", "acc_norm,none", "PIQA", 50),
    ("winogrande", "acc,none", "WinoGrande", 50), ("gsm8k", "exact_match,flexible-extract", "GSM8K", 0),
]
PROMPTS = [
    "The process of photosynthesis",
    "In mathematics, a prime number",
    "Alan Turing was a British",
    "def fibonacci(n):",
    "A baker makes 12 cakes a day. How many cakes does he make in 5 days?\n",
]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- data mix
def data_mix():
    counts = json.loads((ROOT / "data/tokenized/token_counts.json").read_text())
    total_seen = 27_000 * TOK_PER_STEP
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    w = [d[3] for d in DOMAINS]
    a.pie(w, colors=[d[2] for d in DOMAINS], startangle=90, counterclock=False,
          wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2})
    a.text(0, 0, "14.2B\ntokens seen", ha="center", va="center", fontsize=14, weight="bold")
    a.legend([f"{d[1]}  {d[3]:.0%}" for d in DOMAINS], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=9)
    a.set_title("Training mix (sampling weight)", weight="bold")
    y = np.arange(len(DOMAINS))[::-1]
    avail = [sum(counts[d[0]].values()) / 1e9 for d in DOMAINS]
    seen = [d[3] * total_seen / 1e9 for d in DOMAINS]
    b.barh(y, avail, color=[d[2] for d in DOMAINS], alpha=0.25, label="available")
    b.barh(y, seen, color=[d[2] for d in DOMAINS], label="seen in training")
    for yi, av, se in zip(y, avail, seen):
        b.text(av + 0.15, yi, f"{se:.2f}B / {av:.2f}B  ({se / av:.0%} of an epoch)", va="center", fontsize=9)
    b.set_yticks(y, [d[1] for d in DOMAINS])
    b.set_xlim(0, max(avail) * 1.45)
    b.set_xlabel("tokens (billions)")
    b.set_title(f"Tokens per domain: seen vs available ({sum(avail):.1f}B on disk)", weight="bold")
    b.grid(axis="y", visible=False)
    save(fig, "data_mix.png")


# ---------------------------------------------------------------- loss
def read_metrics():
    rows = [json.loads(l) for l in open(ROOT / f"logs/train/{RUN}/metrics.jsonl")]
    tr = [r for r in rows if "loss" in r]
    va = [r for r in rows if "val" in r]
    step = np.array([r["step"] for r in tr])
    loss = np.array([r["loss"] for r in tr])
    ema, e = np.empty_like(loss), loss[0]
    for i, l in enumerate(loss):
        e = 0.99 * e + 0.01 * l if i else l
        ema[i] = e
    return step, loss, ema, va


def loss_plots():
    step, loss, ema, va = read_metrics()
    tok = step * TOK_PER_STEP / 1e9
    vstep = np.array([r["step"] for r in va])
    vtok = vstep * TOK_PER_STEP / 1e9
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    a.plot(tok, loss, color="#cbd5e1", lw=0.6, label="train (raw)")
    (l_ema,) = a.plot([], [], color="#1d2330", lw=2, label="train (smoothed)")
    a.set(xlim=(0, tok[-1]), ylim=(1.8, 6.0), xlabel="tokens seen (billions)", ylabel="cross-entropy loss")
    a.set_title("Training loss", weight="bold")
    a.text(1.0, 5.6, "starts at 11.0 (= ln 49,152)", fontsize=8, color="#6b7280")
    a.legend(loc="upper right", frameon=False)
    lines = []
    for key, label, c, _ in DOMAINS:
        (ln,) = b.plot([], [], color=c, lw=2, label=label)
        lines.append((ln, np.array([r["val"][key] for r in va])))
    b.set(xlim=(0, tok[-1]), ylim=(0.5, 5.0), xlabel="tokens seen (billions)", ylabel="held-out loss")
    b.set_title("Validation loss per domain", weight="bold")
    b.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
    title = fig.suptitle("", fontsize=12)
    raw = a.lines[0]
    fig.tight_layout()

    n = 70
    ends = np.unique(np.geomspace(20, len(step), n).astype(int))

    def draw(i):
        k = ends[min(i, len(ends) - 1)]
        raw.set_data(tok[:k], loss[:k])
        l_ema.set_data(tok[:k], ema[:k])
        m = vstep <= step[k - 1]
        for ln, v in lines:
            ln.set_data(vtok[m], v[m])
        vm = np.mean([v[m][-1] for _, v in lines]) if m.any() else float("nan")
        title.set_text(f"step {step[k - 1]:,}  ·  {tok[k - 1]:.1f}B tokens  ·  train {ema[k - 1]:.2f}  ·  val {vm:.2f}")
        return []

    anim = FuncAnimation(fig, draw, frames=len(ends) + 20)
    anim.save(OUT / "loss.gif", writer=PillowWriter(fps=12), dpi=80)
    draw(len(ends))
    save(fig, "loss.png")
    print("wrote loss.gif")


# ---------------------------------------------------------------- benchmarks
def benchmarks():
    res = {}
    for d, _, _ in MODELS:
        r = {}
        for f in (ROOT / "logs/eval" / d).rglob("results_*.json"):
            r.update(json.loads(f.read_text())["results"])
        res[d] = r
    fig, ax = plt.subplots(figsize=(12, 5))
    x, w = np.arange(len(TASKS)), 0.26
    for i, (d, label, c) in enumerate(MODELS):
        v = [res[d][t][m] * 100 for t, m, _, _ in TASKS]
        bars = ax.bar(x + (i - 1) * w, v, w, color=c, label=f"{label}  ·  avg {np.mean(v):.1f}")
        for bar, val in zip(bars, v):
            ax.text(bar.get_x() + w / 2, val + 0.8, f"{val:.0f}", ha="center", fontsize=7.5)
    for xi, (_, _, _, rnd) in zip(x, TASKS):
        if rnd:
            ax.plot([xi - 1.6 * w, xi + 1.6 * w], [rnd, rnd], color="#111827", ls="--", lw=1)
    ax.plot([], [], color="#111827", ls="--", lw=1, label="random guess")
    ax.set_xticks(x, [t[2] for t in TASKS])
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 95)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    save(fig, "benchmarks.png")


# ---------------------------------------------------------------- architecture
def box(ax, x, y, w, h, text, fc, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec="#1f2937", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, **kw):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color=kw.pop("color", "#1f2937"), lw=kw.pop("lw", 1.3), **kw))


def plus(ax, x, y):
    ax.add_patch(Circle((x, y), 0.17, fc="white", ec="#1f2937", lw=1.3))
    ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=13)


def architecture():
    c = Config(dim=1024, n_layers=24, n_heads=16, n_kv_heads=4, ffn_dim=2816)
    YEL, ORA, BLU, PNK, PUR, GRN, GRY = "#fef3c7", "#fed7aa", "#dbeafe", "#fce7f3", "#ede9fe", "#dcfce7", "#f3f4f6"
    fig, ax = plt.subplots(figsize=(11, 13))
    ax.set(xlim=(0, 10.4), ylim=(0, 14.2), aspect="equal")
    ax.axis("off")
    cx, bw = 3.0, 2.8
    x0 = cx - bw / 2

    ax.text(cx, 0.35, "input token ids", ha="center", fontsize=10, style="italic")
    arrow(ax, cx, 0.55, cx, 1.0)
    box(ax, x0, 1.0, bw, 0.7, f"Token Embedding\n{c.vocab_size:,} × {c.dim:,}", PNK)
    arrow(ax, cx, 1.7, cx, 2.3)

    ax.add_patch(FancyBboxPatch((1.0, 2.3), 4.3, 7.6, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=GRY, ec="#6b7280", lw=1.2, ls="--"))
    ax.text(0.55, 6.1, f"× {c.n_layers}", fontsize=16, weight="bold", ha="center", va="center")
    ax.text(3.15, 9.65, "Decoder block", fontsize=9, color="#4b5563", ha="center")

    ax.plot([cx, cx], [2.3, 3.0], color="#1f2937", lw=1.3)
    ax.plot([cx, 1.35, 1.35, cx - 0.17], [2.65, 2.65, 5.6, 5.6], color="#1f2937", lw=1.3)
    arrow(ax, cx, 2.65, cx, 3.0)
    box(ax, x0, 3.0, bw, 0.5, "RMSNorm", YEL)
    arrow(ax, cx, 3.5, cx, 4.0)
    box(ax, x0, 4.0, bw, 1.1, f"Grouped-Query\nSelf-Attention\n{c.n_heads} Q · {c.n_kv_heads} KV heads · causal", ORA, fs=9.5)
    box(ax, 4.55, 4.3, 0.65, 0.5, "RoPE", "#fde68a", fs=8.5)
    arrow(ax, 4.55, 4.55, x0 + bw, 4.55)
    arrow(ax, cx, 5.1, cx, 5.43)
    plus(ax, cx, 5.6)

    ax.plot([cx, 1.35, 1.35, cx - 0.17], [5.95, 5.95, 8.9, 8.9], color="#1f2937", lw=1.3)
    arrow(ax, cx, 5.77, cx, 6.2)
    box(ax, x0, 6.2, bw, 0.5, "RMSNorm", YEL)
    arrow(ax, cx, 6.7, cx, 7.2)
    box(ax, x0, 7.2, bw, 1.1, f"SwiGLU Feed-Forward\n{c.dim:,} → {c.ffn_dim:,} → {c.dim:,}", BLU, fs=9.5)
    arrow(ax, cx, 8.3, cx, 8.73)
    plus(ax, cx, 8.9)
    arrow(ax, cx, 9.07, cx, 10.4)

    box(ax, x0, 10.4, bw, 0.5, "RMSNorm", YEL)
    arrow(ax, cx, 10.9, cx, 11.4)
    box(ax, x0, 11.4, bw, 0.7, f"Linear → {c.vocab_size:,} logits", PUR)
    arrow(ax, cx, 12.1, cx, 12.6)
    box(ax, x0, 12.6, bw, 0.5, "Softmax", GRN)
    arrow(ax, cx, 13.1, cx, 13.5)
    ax.text(cx, 13.7, "next-token probabilities", ha="center", fontsize=10, style="italic")
    ax.add_patch(FancyArrowPatch((x0, 1.35), (x0, 11.75), connectionstyle="arc3,rad=-0.12", arrowstyle="<|-|>",
                                 mutation_scale=10, ls="--", color="#7c3aed", lw=1.2))
    ax.text(0.35, 11.2, "tied\nweights", fontsize=8.5, color="#7c3aed", ha="center")

    # SwiGLU zoom
    px, pw = 6.0, 4.1
    ax.add_patch(FancyBboxPatch((px, 9.3), pw, 4.5, boxstyle="round,pad=0.02,rounding_size=0.2", fc="white", ec=BLU.replace("db", "93"), lw=1.5))
    ax.text(px + 0.15, 13.5, "SwiGLU FFN", fontsize=11, weight="bold")
    for y in (8.3, 7.2):
        ax.plot([x0 + bw, px], [y, 9.3 if y == 7.2 else 13.8], color="#93c5fd", ls=":", lw=1)
    mx = px + pw / 2
    ax.text(mx, 9.55, f"x  ({c.dim:,})", ha="center", fontsize=9)
    arrow(ax, mx, 9.75, px + 1.0, 10.15)
    arrow(ax, mx, 9.75, px + 3.1, 10.15)
    box(ax, px + 0.3, 10.15, 1.4, 0.6, f"W₁ gate\n{c.dim}→{c.ffn_dim}", BLU, fs=8.5)
    box(ax, px + 2.4, 10.15, 1.4, 0.6, f"W₃ up\n{c.dim}→{c.ffn_dim}", BLU, fs=8.5)
    arrow(ax, px + 1.0, 10.75, px + 1.0, 11.05)
    box(ax, px + 0.45, 11.05, 1.1, 0.42, "SiLU", YEL, fs=9)
    ax.add_patch(Circle((mx, 11.95), 0.17, fc="white", ec="#1f2937", lw=1.3))
    ax.text(mx, 11.94, "×", ha="center", va="center", fontsize=12)
    arrow(ax, px + 1.0, 11.47, mx - 0.14, 11.86)
    arrow(ax, px + 3.1, 10.75, mx + 0.14, 11.86)
    arrow(ax, mx, 12.12, mx, 12.4)
    box(ax, mx - 0.9, 12.4, 1.8, 0.55, f"W₂ down\n{c.ffn_dim}→{c.dim}", BLU, fs=8.5)
    arrow(ax, mx, 12.95, mx, 13.3)

    # GQA zoom
    ax.add_patch(FancyBboxPatch((px, 2.3), pw, 6.4, boxstyle="round,pad=0.02,rounding_size=0.2", fc="white", ec="#fb923c", lw=1.5))
    ax.text(px + 0.15, 8.4, "Grouped-Query Attention", fontsize=11, weight="bold")
    for y in (5.1, 4.0):
        ax.plot([x0 + bw, px], [y, 8.7 if y == 5.1 else 2.3], color="#fdba74", ls=":", lw=1)
    gcol = ["#f97316", "#0ea5e9", "#22c55e", "#a855f7"]
    sx, s, g = px + 0.55, 0.16, 0.05
    ax.text(px + 0.28, 7.72, "Q", fontsize=10, weight="bold", ha="center", va="center")
    ax.text(px + 0.28, 6.72, "K", fontsize=10, weight="bold", ha="center", va="center")
    ax.text(px + 0.28, 6.12, "V", fontsize=10, weight="bold", ha="center", va="center")
    for h in range(c.n_heads):
        grp = h // (c.n_heads // c.n_kv_heads)
        qx = sx + h * (s + g) + grp * 0.06
        ax.add_patch(Rectangle((qx, 7.6), s, 0.25, fc=gcol[grp], ec="none"))
        kx = sx + (grp * 4 + 1.5) * (s + g) + grp * 0.06
        ax.plot([qx + s / 2, kx + s / 2], [7.6, 6.85], color=gcol[grp], lw=0.7, alpha=0.7)
    for grp in range(c.n_kv_heads):
        kx = sx + (grp * 4 + 1.5) * (s + g) + grp * 0.06
        ax.add_patch(Rectangle((kx, 6.6), s, 0.25, fc=gcol[grp], ec="#111827", lw=0.8))
        ax.add_patch(Rectangle((kx, 6.0), s, 0.25, fc=gcol[grp], ec="#111827", lw=0.8, alpha=0.6))
    ax.text(mx, 5.55, f"{c.n_heads} query heads share {c.n_kv_heads} key/value heads\n→ {c.n_heads // c.n_kv_heads}× smaller KV cache",
            ha="center", fontsize=8.5, color="#374151")
    box(ax, px + 0.4, 4.35, pw - 0.8, 0.45, "RoPE on Q, K  (θ = 500,000)", "#fde68a", fs=8.5)
    arrow(ax, mx, 4.35, mx, 4.05)
    box(ax, px + 0.4, 3.45, pw - 0.8, 0.6, f"softmax(QKᵀ / √{c.dim // c.n_heads} + causal mask) · V", ORA, fs=8.5)
    arrow(ax, mx, 3.45, mx, 3.15)
    box(ax, px + 0.4, 2.6, pw - 0.8, 0.55, f"W_O  {c.dim:,} → {c.dim:,}", ORA, fs=8.5)

    ax.text(px + pw / 2, 1.25,
            f"d_model {c.dim:,}  ·  layers {c.n_layers}  ·  heads {c.n_heads}/{c.n_kv_heads}  ·  head dim {c.dim // c.n_heads}\n"
            f"FFN {c.ffn_dim:,}  ·  context {c.max_seq_len:,}  ·  vocab {c.vocab_size:,}  ·  321M params\n"
            "pre-norm · no biases · tied embeddings",
            ha="center", va="center", fontsize=8.8, color="#1f2937",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f9fafb", ec="#d1d5db"))
    save(fig, "architecture.png")


# ---------------------------------------------------------------- decoding
def load_model(step):
    ck = torch.load(ROOT / f"checkpoints/{RUN}/step_{step:06d}.pt", map_location="cuda", weights_only=False)
    cfg = ck["config"]
    m = Llama(Config(**cfg) if isinstance(cfg, dict) else cfg).cuda().eval()
    m.load_state_dict(ck["model"])
    return m


@torch.no_grad()
def decode(m, tok, prompt, n=60, rep=1.1):
    ids = torch.tensor([tok.encode(prompt).ids], device="cuda")
    steps = []
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = m(ids)[0, -1].float()
        seen = ids[0].unique()
        lg[seen] = torch.where(lg[seen] > 0, lg[seen] / rep, lg[seen] * rep)
        p = lg.softmax(-1)
        nxt = int(p.argmax())
        top_p, top_i = p.topk(5)
        steps.append({"id": nxt, "text": tok.decode([nxt]), "p": float(p[nxt]),
                      "top": [[tok.decode([i]), float(q)] for i, q in zip(top_i.tolist(), top_p.tolist())]})
        if nxt == 0:
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device="cuda")], 1)
    return steps


def decoding():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "data/tokenized/tokenizer.json"))
    tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers>=1.0 only
    out = {}
    for step in (2000, 8000, 27000):
        m = load_model(step)
        out[step] = {p: decode(m, tok, p) for p in PROMPTS}
        del m
        torch.cuda.empty_cache()
    (OUT / "decode_examples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("wrote decode_examples.json")
    token_figure(out[27000], [PROMPTS[1], PROMPTS[4]])


def token_figure(res, prompts):
    cmap = LinearSegmentedColormap.from_list("p", ["#fca5a5", "#fde68a", "#86efac"])
    fig = plt.figure(figsize=(12, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(0, 430))
    ax.axis("off")
    r = fig.canvas.get_renderer()
    y, fs, lh = 400, 10.5, 24
    for title, p in zip(["Prose", "Math word problem → Python (TinyGSM format)"], prompts):
        ax.text(20, y, title, fontsize=11, weight="bold")
        y -= lh + 6
        x = 20
        pieces = [(p, None)] + [(s["text"] if s["id"] else "<EOS>", s["p"]) for s in res[p]]
        for text, prob in pieces:
            for k, part in enumerate(text.split("\n")):
                if k:
                    x, y = 20, y - lh
                if not part:
                    continue
                kw = {"color": "#6b7280"} if prob is None else {
                    "bbox": dict(boxstyle="square,pad=0.12", fc=cmap(prob), ec="none") if part != "<EOS>"
                    else dict(boxstyle="round,pad=0.2", fc="#1f2937", ec="none"),
                    "color": "white" if part == "<EOS>" else "#111827"}
                t = ax.text(x, y, part.replace(" ", "\u00a0"), fontsize=fs, family="DejaVu Sans Mono", va="baseline", **kw)
                bb = t.get_window_extent(renderer=r)
                wdt = bb.width * 1200 / fig.bbox.width
                if x + wdt > 1180:
                    t.remove()
                    x, y = 20, y - lh
                    t = ax.text(x, y, part.lstrip().replace(" ", "\u00a0"), fontsize=fs, family="DejaVu Sans Mono", va="baseline", **kw)
                    wdt = t.get_window_extent(renderer=r).width * 1200 / fig.bbox.width
                x += wdt + 2
        y -= lh * 1.9
    cax = fig.add_axes([0.62, 0.06, 0.3, 0.035])
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=cax, orientation="horizontal").set_label(
        "probability the model gave the chosen token", fontsize=9)
    ax.text(20, 22, "grey = prompt  ·  greedy decoding, repetition penalty 1.1  ·  final checkpoint (step 27,000)",
            fontsize=9, color="#4b5563")
    save(fig, "decoding.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    what = sys.argv[1:] or ["data_mix", "loss_plots", "benchmarks", "architecture", "decoding"]
    for name in what:
        globals()[name]()
