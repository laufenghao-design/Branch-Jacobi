#!/usr/bin/env bash
set -eu
work=$1
gpus=$2
for model in 4b 8b; do
    for stage in fetch prepare generate assemble cache; do
        python "$(dirname "$0")/../data/run.py" "$stage" \
            --model "$model" --work-dir "$work" --gpus "$gpus"
    done
done
