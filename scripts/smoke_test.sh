#!/bin/bash -l
# Tiny local sanity run (CPU or a single XPU tile). Uses a handful of assays and
# a few pairs each — just exercises the data -> pairs -> DPO -> eval path.
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${1:-cpu}"

python -m src.train --device "$DEVICE" \
    --max-assays 8 --pairs-per-assay 40 --min-score-gap-z 0.3 \
    --epochs 1 --batch-size 2 --lora-rank 8 \
    --log-every 5 --eval-every-epochs 1 --eval-on val \
    --ckpt-dir runs/smoke/checkpoints

python -m src.eval_cli --device "$DEVICE" --split test --baseline \
    --ckpt runs/smoke/checkpoints/best.pt
