#!/usr/bin/env bash
set -euo pipefail

: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
: "${PRETRAIN_CKPT:?Set PRETRAIN_CKPT}"
: "${FINETUNE_CKPT:?Set FINETUNE_CKPT}"

python tools/profile_complexity.py \
  --official-dir . \
  --checkpoint "$FINETUNE_CKPT" \
  --pretrain-checkpoint "$PRETRAIN_CKPT" \
  --output-dir "${PROFILE_OUT:-$OUTPUT_ROOT/profile}" \
  --crop-size 96 --patterns "${PATTERNS:-all}" \
  --roi-size 32 --roi-initial 2 --roi-rescue 2 --roi-routing scout
