"""Serve ui/ static files plus a /api/generate playground backed by a checkpoint."""
import json, sys, threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts/train"))
from model import Config, Llama

CKPT = ROOT / "checkpoints"
tok = Tokenizer.from_file(str(ROOT / "data/tokenized/tokenizer.json"))
tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers>=1.0 only
lock, cache = threading.Lock(), {}


def load(name):
    if name not in cache:
        cache.clear()
        ck = torch.load(CKPT / name, map_location="cuda", weights_only=False)
        cfg = ck["config"]
        m = Llama(Config(**cfg) if isinstance(cfg, dict) else cfg).cuda().eval()
        m.load_state_dict(ck["model"])
        cache[name] = m
    return cache[name]


@torch.no_grad()
def generate(ckpt, prompt, max_tokens=100, temperature=0.7, top_p=0.9, rep_penalty=1.1):
    m = load(ckpt)
    ids = torch.tensor([tok.encode(prompt).ids], device="cuda")
    steps, reason = [], "max_tokens"
    for _ in range(max_tokens):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = m(ids[:, -m.cos.shape[0]:])[0, -1].float()
        seen = ids[0].unique()
        lg[seen] = torch.where(lg[seen] > 0, lg[seen] / rep_penalty, lg[seen] * rep_penalty)
        if temperature == 0:
            probs = lg.softmax(-1)
            nxt = probs.argmax()
        else:
            probs = (lg / temperature).softmax(-1)
            sp, si = probs.sort(descending=True)
            keep = sp.cumsum(0) - sp < top_p
            nxt = si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1)[0]]
        top_p5, top_i5 = probs.topk(5)
        steps.append({"id": nxt.item(), "text": tok.decode([nxt.item()]), "p": probs[nxt].item(),
                      "top": [[tok.decode([i]), p] for i, p in zip(top_i5.tolist(), top_p5.tolist())]})
        if nxt.item() == 0:
            reason = "eos"
            break
        ids = torch.cat([ids, nxt.view(1, 1)], 1)
    return {"prompt_tokens": len(tok.encode(prompt).ids), "steps": steps, "stop": reason}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/checkpoints":
            return self.send_json(sorted(str(p.relative_to(CKPT)) for p in CKPT.glob("*/*.pt")))
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/generate":
            return self.send_json({"error": "not found"}, 404)
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            with lock:
                out = generate(req.pop("ckpt"), **req)
            self.send_json(out)
        except Exception as e:
            self.send_json({"error": repr(e)}, 500)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18431
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(ROOT / "ui"))).serve_forever()
