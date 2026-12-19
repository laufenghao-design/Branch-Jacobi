#!/usr/bin/env bash
set -eu
model=$1
work=$2
case "$model" in
    4b|8b) ;;
    *) echo "Usage: bash scripts/train.sh {4b|8b} WORK_DIR" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
torchrun --standalone --nproc_per_node=4 scripts/train.py \
    --target "$work/models/$model" \
    --draft-config "configs/drafters/qwen3-$model-depth-3-block-16.json" \
    --cache-manifest "$work/$model/manifests/cache_manifest.json" \
    --output "$work/checkpoints/qwen3-$model/full" --objective branch-jacobi
