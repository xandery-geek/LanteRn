#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
config_path="${1:-configs/tetris_sft_2gpu.yaml}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export SWANLAB_MODE="${SWANLAB_MODE:-offline}"

exec env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \
  conda run --no-capture-output -n lvr \
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  -m src.train.train_sft "$config_path"
