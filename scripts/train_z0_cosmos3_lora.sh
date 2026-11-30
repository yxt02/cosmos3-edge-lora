#!/usr/bin/env bash
# Train Cosmos3-Edge LoRA on Z0 pour_water (162 episodes, 8D left arm + gripper) on 2x 47GB RTX 4090.
# Usage:
#   MODE=smoke DATASET_ROOT=./datasets/z0_pour_water_cosmos3 bash scripts/train_z0_cosmos3_lora.sh
#   MODE=full  DATASET_ROOT=./datasets/z0_pour_water_cosmos3 bash scripts/train_z0_cosmos3_lora.sh

set -euo pipefail

MODE="${MODE:-smoke}"
NUM_GPUS="${NUM_GPUS:-2}"
DATASET_ROOT="${DATASET_ROOT:-./datasets/z0_pour_water_cosmos3}"
OUT_BASE="${OUT_BASE:-./outputs}"

if [[ "${MODE}" == "smoke" ]]; then
  EPISODES_ARG="--dataset.episodes=[0,1,2,3,4]"
  BATCH_SIZE=4
  GRAD_ACCUM=2
  STEPS=500
  SAVE_FREQ=250
  WARMUP=20
  DECAY=500
  OUT_DIR="${OUT_BASE}/cosmos3_edge_z0_smoke"
elif [[ "${MODE}" == "full" ]]; then
  EPISODES_ARG=""
  BATCH_SIZE=8
  GRAD_ACCUM=4
  STEPS=16000
  SAVE_FREQ=4000
  WARMUP=500
  DECAY=16000
  OUT_DIR="${OUT_BASE}/cosmos3_edge_z0_full"
else
  echo "Unknown MODE=${MODE}. Use MODE=smoke or MODE=full." >&2
  exit 1
fi

accelerate launch --num_processes="${NUM_GPUS}" "$(which lerobot-train)" \
  --policy.type=cosmos3_edge \
  --policy.pretrained_path=lerobot/Cosmos3-Edge \
  --policy.load_action_modules=false \
  --policy.gradient_checkpointing=true \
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
  --peft.method_type=LORA \
  --peft.r=16 \
  --peft.lora_alpha=32 \
  --policy.optimizer_lr=5e-4 \
  --policy.optimizer_weight_decay=0.0 \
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
  --job_name="cosmos3_edge_z0_${MODE}"
