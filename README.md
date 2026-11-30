# cosmos3-edge-lora

Cosmos3-Edge (4.6B World Action Model) LoRA post-training, dataset preparation, and 16GB GPU inference optimization pipeline based on Hugging Face **LeRobot** (`0.7.1`, commit `e5be0c16b`).

## 1. Repository Layout (Unified Local & Symlink Paths)

All scripts resolve paths automatically relative to this repo root. Put files or create symlinks into the pre-created directories below (all data/weights/outputs are gitignored):

```text
cosmos3-edge-lora/
├── raw_datasets/           # Raw v2.1 datasets (e.g. raw_datasets/pour_water/{2026.10.12,2026.11.17})
├── datasets/               # Converted v3.0 dataset (datasets/z0_pour_water_cosmos3)
├── pretrained_models/      # Local base weights (pretrained_models/Cosmos3-Edge, optional; falls back to Hub)
├── checkpoints/            # Training checkpoints (cosmos3_edge_z0_smoke / cosmos3_edge_z0_full)
├── outputs/                # Benchmark & verification visuals (outputs/bench, outputs/verify)
├── scripts/
│   ├── prepare_z0_cosmos3_dataset.py
│   ├── verify_z0_cosmos3_batch.py
│   ├── bench_cosmos3_edge.py
│   └── train_z0_cosmos3_lora.sh
├── setup_env.sh
└── requirements.txt
```

Example symlinks on a new machine:

```bash
mkdir -p raw_datasets/pour_water
ln -s /path/to/pour_water/2026.10.12 raw_datasets/pour_water/2026.10.12
ln -s /path/to/pour_water/2026.11.17 raw_datasets/pour_water/2026.11.17
ln -s /path/to/z0_pour_water_cosmos3 datasets/z0_pour_water_cosmos3
ln -s /path/to/Cosmos3-Edge pretrained_models/Cosmos3-Edge
```

## 2. Environment Setup

```bash
git clone https://github.com/yxt02/cosmos3-edge-lora.git
cd cosmos3-edge-lora
bash setup_env.sh
conda activate cosmos3_edge
```

Exact package snapshot from the verified RTX 4080 Super environment is in `requirements.txt`.

## 3. 16GB GPU Inference Benchmark (RTX 4080 Super, `chunk_size=32`, 3 cameras)

With `bfloat16`, Wan2.2 VAE tiling/slicing, and `256`-tier canvas (`160x288` per view -> `256x320` composed canvas) + `torch.compile`:

| Preset | Avg Chunk Latency | Peak VRAM | Notes |
| --- | ---: | ---: | --- |
| `steps=30, cfg=3.0` (480 tier, eager) | 9273.5 ms | 9.04 GiB | Default sim-style baseline |
| `steps=30, cfg=3.0` (256 tier, compiled) | 2158.6 ms | 8.61 GiB | Canvas downscaled to 256 tier |
| `steps=8, cfg=1.0` (256 tier, compiled) | 316.6 ms | 8.61 GiB | Fast sampling without CFG |
| `steps=4, cfg=1.0` (256 tier, compiled) | **162.2 ms** | **8.61 GiB** | Real-time 32-step chunk inference |
| `steps=4, cfg=1.0` + VAE video decode | 1243.1 ms | 9.21 GiB | Saves imagined future `mp4` |

Run directly without extra path flags:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/bench_cosmos3_edge.py --compile
```

## 4. Dataset Preparation & Verification (v2.1 -> v3.0)

Merges `raw_datasets/pour_water/*`, extracts the active 8-DoF left-arm + binary gripper action/state (`left_joint_0..6, left_gripper_0`), reorders cameras to `[head, hand_left, hand_right]`, converts to LeRobot v3.0, and computes `q01`/`q99` quantiles:

```bash
python scripts/prepare_z0_cosmos3_dataset.py
python scripts/verify_z0_cosmos3_batch.py
```

## 5. Dual-GPU LoRA Post-Training (2x 47GB RTX 4090)

```bash
# Smoke test (5 episodes, 500 steps, ~10 min)
MODE=smoke bash scripts/train_z0_cosmos3_lora.sh

# Full LoRA training (162 episodes, 16,000 microsteps, Power EMA)
MODE=full bash scripts/train_z0_cosmos3_lora.sh
```
