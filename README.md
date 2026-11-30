# cosmos3-edge-lora

Cosmos3-Edge (4.6B World Action Model) LoRA post-training, dataset preparation, and 16GB GPU inference optimization pipeline based on Hugging Face **LeRobot** (`0.7.1`, commit `e5be0c16b`).

## 1. Environment Setup

Run on a CUDA machine (Python 3.12 + PyTorch 2.15 + LeRobot):

```bash
git clone https://github.com/yxt02/cosmos3-edge-lora.git
cd cosmos3-edge-lora
bash setup_env.sh
conda activate cosmos3_edge
```

The exact frozen package list from the verified 16GB RTX 4080 Super environment is recorded in `requirements.txt`.

## 2. 16GB GPU Inference Benchmark (RTX 4080 Super, `chunk_size=32`, 3 cameras)

With `bfloat16`, Wan2.2 VAE tiling/slicing, and `256`-tier canvas (`160x288` per view -> `256x320` composed canvas) + `torch.compile`:

| Preset | Avg Chunk Latency | Peak VRAM | Notes |
| --- | ---: | ---: | --- |
| `steps=30, cfg=3.0` (480 tier, eager) | 9273.5 ms | 9.04 GiB | Default sim-style baseline |
| `steps=30, cfg=3.0` (256 tier, compiled) | 2158.6 ms | 8.61 GiB | Canvas downscaled to 256 tier |
| `steps=8, cfg=1.0` (256 tier, compiled) | 316.6 ms | 8.61 GiB | Fast sampling without CFG |
| `steps=4, cfg=1.0` (256 tier, compiled) | **162.2 ms** | **8.61 GiB** | Real-time 32-step chunk inference |
| `steps=4, cfg=1.0` + VAE video decode | 1243.1 ms | 9.21 GiB | Saves imagined future `mp4` |

Run the benchmark locally:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/bench_cosmos3_edge.py --view_h 160 --view_w 288 --compile
```

## 3. Dataset Preparation (LeRobot v2.1 -> v3.0 for Cosmos3)

Merges multi-session Z0 v2.1 datasets, extracts the active 8-DoF left-arm + binary gripper action/state (`left_joint_0..6, left_gripper_0`), reorders cameras to `[head, hand_left, hand_right]`, converts to LeRobot v3.0, and computes `q01`/`q99` quantiles in `meta/stats.json`:

```bash
python scripts/prepare_z0_cosmos3_dataset.py \
  --src_dirs /path/to/pour_water/2026.10.12 /path/to/pour_water/2026.11.17 \
  --out_dir ./datasets/z0_pour_water_cosmos3

python scripts/verify_z0_cosmos3_batch.py --dataset_root ./datasets/z0_pour_water_cosmos3
```

## 4. Dual-GPU LoRA Post-Training (2x 47GB RTX 4090)

First run a 5-episode, 500-step overfit smoke test, then run full training (162 episodes, 16,000 microsteps, Power EMA):

```bash
# Smoke test (~10 min)
MODE=smoke DATASET_ROOT=./datasets/z0_pour_water_cosmos3 bash scripts/train_z0_cosmos3_lora.sh

# Full LoRA training
MODE=full DATASET_ROOT=./datasets/z0_pour_water_cosmos3 bash scripts/train_z0_cosmos3_lora.sh
```
