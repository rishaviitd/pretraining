"""Convert a training checkpoint to a Hugging Face Llama model and verify the logits match.

usage: python scripts/eval/01_to_hf.py checkpoints/<run>/step_XXXXXX.pt
writes: checkpoints/hf/<run>_step_XXXXXX/
"""
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
from model import Config, Llama

RENAME = {"attn_norm": "input_layernorm", "mlp_norm": "post_attention_layernorm",
          "attn.wq": "self_attn.q_proj", "attn.wk": "self_attn.k_proj", "attn.wv": "self_attn.v_proj",
          "attn.wo": "self_attn.o_proj", "mlp.w1": "mlp.gate_proj", "mlp.w3": "mlp.up_proj", "mlp.w2": "mlp.down_proj"}


def hf_name(k):
    if k == "embed.weight":
        return "model.embed_tokens.weight"
    if k == "norm.weight":
        return "model.norm.weight"
    for a, b in RENAME.items():
        k = k.replace(f".{a}.", f".{b}.")
    return "model." + k


def main():
    src = Path(sys.argv[1])
    out = ROOT / "checkpoints/hf" / f"{src.parent.name}_{src.stem}"
    ck = torch.load(src, map_location="cpu", weights_only=False)
    c = ck["config"] if isinstance(ck["config"], Config) else Config(**ck["config"])

    cfg = LlamaConfig(vocab_size=c.vocab_size, hidden_size=c.dim, intermediate_size=c.ffn_dim,
                      num_hidden_layers=c.n_layers, num_attention_heads=c.n_heads, num_key_value_heads=c.n_kv_heads,
                      max_position_embeddings=c.max_seq_len, rms_norm_eps=c.norm_eps, tie_word_embeddings=True,
                      rope_parameters={"rope_type": "default", "rope_theta": c.rope_theta},
                      bos_token_id=0, eos_token_id=0, attention_bias=False, mlp_bias=False)
    hf = LlamaForCausalLM(cfg)
    sd = {hf_name(k): v for k, v in ck["model"].items() if k != "lm_head.weight"}
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf.tie_weights()

    ours = Llama(c)
    ours.load_state_dict(ck["model"])
    x = torch.randint(0, c.vocab_size, (2, 256))
    with torch.no_grad():
        diff = (ours.eval()(x) - hf.eval()(x).logits).abs().max().item()
    print(f"max |logit diff| ours vs HF = {diff:.2e}")
    assert diff < 1e-3, "conversion mismatch"

    hf.save_pretrained(out)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(ROOT / "data/tokenized/tokenizer.json"),
                                  eos_token="<|endoftext|>", bos_token="<|endoftext|>", unk_token="<|endoftext|>")
    tok.pad_token = tok.eos_token
    tok.save_pretrained(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
