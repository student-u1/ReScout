#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the parent directory containing BRATS2023}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
: "${PRETRAIN_CKPT:?Set PRETRAIN_CKPT}"
: "${FINETUNE_CKPT:?Set FINETUNE_CKPT}"

python tools/export_visuals.py \
  --official-dir . \
  --data-parent "$DATA_ROOT" \
  --checkpoint "$FINETUNE_CKPT" \
  --pretrain-checkpoint "$PRETRAIN_CKPT" \
  --output-dir "${VISUAL_OUT:-$OUTPUT_ROOT/visuals}" \
  --model-name ReScout \
  --crop-size 96 --overlap 0.5 --et-threshold 500 \
  --patterns "${PATTERNS:-all}" \
  --max-cases "${MAX_CASES:-0}" \
  --export-visuals --save-predictions --model-label ReScout \
  --roi-size 32 --roi-initial 2 --roi-rescue 2 --roi-routing scout
