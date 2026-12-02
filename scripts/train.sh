#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the parent directory containing BRATS2023}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for checkpoints and logs}"
: "${PRETRAIN_CKPT:?Set PRETRAIN_CKPT to the independently trained UniEncoder checkpoint}"

GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-40}"
RESUME_ARGS=()
if [[ -n "${RESUME_CKPT:-}" ]]; then
  RESUME_ARGS=(--resume_checkpoint "$RESUME_CKPT")
fi

python main.py \
  --gpu_ids "$GPU_ID" \
  --data_path "$DATA_ROOT" \
  --log_root "$OUTPUT_ROOT/finetune" \
  --dataset_name BRATS2023 \
  --split_type Normal \
  --model_name ReScout \
  --uni_encoder_name UniEncoder \
  --uni_encoder_checkpoint "$PRETRAIN_CKPT" \
  --batch_size 1 \
  --gradient_accumulation_steps 4 \
  --num_workers 4 \
  --persistent_workers \
  --prefetch_factor 2 \
  --amp --bfloat16 --no-compile \
  --base_lr 3e-4 --warmup_lr 1e-5 --min_lr 1e-6 \
  --warmup_ratio 0.05 --weight_decay 1e-4 --layer_decay 0.75 \
  --iter_per_epoch 250 --num_epochs 600 --crop_size 96 --seed "$SEED" \
  --roi_size 32 --roi_initial 2 --roi_rescue 2 --roi_routing scout \
  --roi_coarse_weight 0.5 --roi_initial_weight 0.25 --roi_scout_weight 0.2 \
  --wandb_mode disabled \
  "${RESUME_ARGS[@]}"
