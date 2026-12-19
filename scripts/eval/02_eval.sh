#!/usr/bin/env bash
# Run the base-model benchmark suite on one model.
# usage: scripts/eval/02_eval.sh <hf_path_or_hub_id> <name> [gpu]
# writes: logs/eval/<name>/ (lm-eval results json + samples)
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate

MODEL=$1 NAME=$2 GPU=${3:-1}
TASKS=sciq,arc_easy,arc_challenge,hellaswag,piqa,winogrande,openbookqa,gsm8k

CUDA_VISIBLE_DEVICES=$GPU lm_eval --model hf \
  --model_args "pretrained=$MODEL,dtype=bfloat16" \
  --tasks "$TASKS" --batch_size auto \
  --output_path "logs/eval/$NAME" --log_samples
