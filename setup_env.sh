#!/usr/bin/env bash
# Reproducible environment setup for Cosmos3-Edge LoRA training & 16GB inference.
# Tested on Python 3.12.16 + PyTorch 2.15.0 + CUDA 13.x + LeRobot commit e5be0c16b.

set -euo pipefail

ENV_NAME="${ENV_NAME:-cosmos3_edge}"
LEROBOT_DIR="${LEROBOT_DIR:-./lerobot}"
LEROBOT_COMMIT="e5be0c16b"

echo "[1/4] Creating conda environment '${ENV_NAME}' (Python 3.12)..."
conda create -y -n "${ENV_NAME}" python=3.12
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "[2/4] Cloning huggingface/lerobot at verified commit ${LEROBOT_COMMIT}..."
if [[ ! -d "${LEROBOT_DIR}" ]]; then
  git clone https://github.com/huggingface/lerobot.git "${LEROBOT_DIR}"
fi
git -C "${LEROBOT_DIR}" fetch origin
git -C "${LEROBOT_DIR}" checkout "${LEROBOT_COMMIT}"

echo "[3/4] Installing lerobot[cosmos3,peft,dataset] and pinned core packages..."
pip install -e "${LEROBOT_DIR}[cosmos3,peft,dataset]"
pip install \
  "diffusers==0.39.0" \
  "peft==0.22.0" \
  "transformers==5.22.2" \
  "accelerate==1.16.0" \
  "huggingface-hub==1.33.0" \
  "jsonlines==4.0.0" \
  "opencv-python-headless==4.13.0.92"

echo "[4/4] Verifying Cosmos3Policy import..."
python -c "import torch, diffusers, peft; from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3Policy; print('torch:', torch.__version__, 'diffusers:', diffusers.__version__, 'peft:', peft.__version__, 'Cosmos3 OK')"
