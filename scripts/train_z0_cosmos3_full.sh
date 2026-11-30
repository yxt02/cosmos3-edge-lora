#!/usr/bin/env bash
# Full generation-stream fine-tuning (~1.4B trainable params: video + action pathways) of Cosmos3-Edge on 2x 47GB RTX 4090.
# Understanding pathway and vision encoder remain frozen (train_gen_stream_only=true, freeze_vision_encoder=true).
# Usage:
#   MODE=smoke bash scripts/train_z0_cosmos3_full.sh   # 5 episodes, 500 steps overfit check
#   MODE=full  bash scripts/train_z0_cosmos3_full.sh   # all 162 episodes, 16000 steps (8000 optimizer updates)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${MODE:-smoke}"
NUM_GPUS="${NUM_GPUS:-2}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/datasets/z0_pour_water_cosmos3}"
OUT_BASE="${OUT_BASE:-${REPO_ROOT}/checkpoints}"
GRAD_CKPT="${GRAD_CKPT:-true}"

if [[ -n "${PRETRAINED_PATH:-}" ]]; then
  MODEL_PATH="${PRETRAINED_PATH}"
elif [[ -d "${REPO_ROOT}/pretrained_models/Cosmos3-Edge" ]]; then
  MODEL_PATH="${REPO_ROOT}/pretrained_models/Cosmos3-Edge"
else
  MODEL_PATH="lerobot/Cosmos3-Edge"
fi

if [[ "${MODE}" == "smoke" ]]; then
  EPISODES_ARG="--dataset.episodes=[0,1,2,3,4]"
  BATCH_SIZE="${BATCH_SIZE:-8}"
  GRAD_ACCUM="${GRAD_ACCUM:-2}"
  STEPS="${STEPS:-500}"
  SAVE_FREQ="${SAVE_FREQ:-250}"
  WARMUP="${WARMUP:-20}"
  DECAY="${DECAY:-500}"
  OUT_DIR="${OUT_BASE}/cosmos3_edge_z0_full_smoke"
elif [[ "${MODE}" == "full" ]]; then
  EPISODES_ARG=""
  BATCH_SIZE="${BATCH_SIZE:-16}"
  GRAD_ACCUM="${GRAD_ACCUM:-2}"
  STEPS="${STEPS:-16000}"
  SAVE_FREQ="${SAVE_FREQ:-4000}"
  WARMUP="${WARMUP:-500}"
  DECAY="${DECAY:-16000}"
  OUT_DIR="${OUT_BASE}/cosmos3_edge_z0_full"
else
  echo "Unknown MODE=${MODE}. Use MODE=smoke or MODE=full." >&2
  exit 1
fi

accelerate launch --num_processes="${NUM_GPUS}" "$(which lerobot-train)" \
  --policy.type=cosmos3_edge \
  --policy.pretrained_path="${MODEL_PATH}" \
  --policy.load_action_modules=false \
  --policy.train_gen_stream_only=true \
  --policy.freeze_vision_encoder=true \
  --policy.gradient_checkpointing="${GRAD_CKPT}" \
  --policy.use_state=true \
  --policy.idle_state=true \
  --policy.domain_id=0 \
  --policy.chunk_size=32 \
  --policy.n_action_steps=16 \
  --policy.view_size="[160,288]" \
  --policy.view_description="The top row shows the head camera. The bottom row shows the left wrist camera on the left and the right wrist camera on the right." \
  --policy.num_inference_steps=4 \
  --policy.guidance_scale=1.0 \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=5e-5 \
  --policy.optimizer_weight_decay=0.05 \
  --policy.scheduler_warmup_steps="${WARMUP}" \
  --policy.scheduler_decay_steps="${DECAY}" \
  --dataset.repo_id=z0_pour_water_cosmos3 \
  --dataset.root="${DATASET_ROOT}" \
  ${EPISODES_ARG} \
  --accelerator.mixed_precision=bf16 \
  --accelerator.gradient_accumulation.steps="${GRAD_ACCUM}" \
  --tf32=false \
  --ema.type=power \
  --ema.sigma_rel=0.1 \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --log_freq=25 \
  --num_workers=8 \
  --output_dir="${OUT_DIR}" \
  --job_name="cosmos3_edge_z0_full_${MODE}"
