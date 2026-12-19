# Architecture

Two reference paths for a ~1B decoder-only model: **Llama 3.2-1B** (Meta, Sep 2024) and **Qwen3-1.7B** (Alibaba, Apr 2025).

## Shared block (both)

```
tokens -> embedding
  repeat N layers:
    x = x + Attention(RMSNorm(x))     # GQA + RoPE, causal
    x = x + MLP(RMSNorm(x))           # SwiGLU
-> RMSNorm -> lm_head -> logits
```

| Component | Choice |
|---|---|
| Norm | RMSNorm, pre-norm |
| Attention | Grouped-query attention (GQA), causal |
| Positions | RoPE |
| MLP | SwiGLU: `down(silu(gate(x)) * up(x))` |
| Bias | None |

## Configs

| Setting | Llama 3.2-1B | Qwen3-1.7B |
|---|---|---|
| Released | Sep 2024 | Apr 2025 |
| Layers | 16 | 28 |
| Hidden size | 2048 | 2048 |
| Query heads | 32 | 16 |
| KV heads | 8 | 8 |
| Head dim | 64 | 128 |
| MLP size | 8192 | 6144 |
| Vocab | 128,256 | 151,936 |
| RoPE theta | 500,000 | 1,000,000 |
| QK-norm | No | Yes (RMSNorm on q, k per head) |
| Tied embeddings | Yes | Yes |
| RMSNorm eps | 1e-5 | 1e-6 |
| Params | ~1.24B | ~1.7B |

## Key difference

| | Llama | Qwen3 |
|---|---|---|
| Shape | Shallow, wide MLP | Deeper, narrower MLP |
| QK-norm | No | Yes, more stable training |
