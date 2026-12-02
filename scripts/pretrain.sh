#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the parent directory containing BRATS2023}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for checkpoints and logs}"

GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-40}"

python pretrain.py \
  --gpu_ids "$GPU_ID" \
  --data_path "$DATA_ROOT" \
  --log_root "$OUTPUT_ROOT/pretrain" \
  --dataset_name BRATS2023 \
  --split_type Normal \
  --model_name UniEncoder \
  --batch_size 4 \
  --num_workers 4 \
  --persistent_workers \
  --prefetch_factor 2 \
  --amp --bfloat16 --no-compile \
  --crop_size 96 \
  --mask_ratio 0.75 \
  --seed "$SEED" \
  --warmup_lr 1e-5 --warmup_ratio 0.05 \
  --base_lr 5e-4 --min_lr 1e-6 \
  --use_ema --ema_validate_interval 1 --ema_validate_start_epoch 500 \
  --iter_per_epoch 250 --num_epochs 600 \
  --wandb_mode disabled
