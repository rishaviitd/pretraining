#!/bin/bash
# Launch pretraining on all GPUs. Usage: ./train.sh --run NAME [train.py args...]
set -e
cd "$(dirname "$0")"
source ../../.venv/bin/activate
export CC=~/awaaz-notebook-datavol/training/cuda-12.8/bin/gcc CXX=~/awaaz-notebook-datavol/training/cuda-12.8/bin/g++
export OMP_NUM_THREADS=8
torchrun --nproc_per_node "$(nvidia-smi -L | wc -l)" train.py "$@"
