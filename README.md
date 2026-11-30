# cosmos3-edge-lora

基于 Hugging Face **LeRobot**（`0.7.1`，commit `e5be0c16b`）整理的 **Cosmos3-Edge（4.6B 世界动作模型）** 完整流程，涵盖 **v2.1 $\rightarrow$ v3.0 数据集准备、双卡 47G LoRA 后训练、16GB 消费级显卡推理加速优化与预测视频可视化**。

---

## 1. 仓库目录结构（统一相对路径 + 软链接管理）

所有脚本均自动相对于仓库根目录解析默认路径。只需将真实数据、权重文件放入或软链接到对应预设目录即可（所有数据、权重、训练产出均已在 `.gitignore` 中屏蔽，不会误传至 GitHub）：

```text
cosmos3-edge-lora/
├── raw_datasets/           # 原始 v2.1 数据集（如 raw_datasets/pour_water/{2026.10.12,2026.11.17}）
├── datasets/               # 转换后的 v3.0 数据集（默认读取 datasets/z0_pour_water_cosmos3）
├── pretrained_models/      # 本地预训练底座权重（可选 pretrained_models/Cosmos3-Edge；未放时自动走 Hub）
├── checkpoints/            # 训练输出检查点（cosmos3_edge_z0_smoke / cosmos3_edge_z0_full）
├── outputs/                # 推理测速与拼图检查结果（outputs/bench、outputs/verify）
├── scripts/
│   ├── prepare_z0_cosmos3_dataset.py   # 多数据集合并、切片前 8 维并转 v3.0 + 计算 q01/q99
│   ├── verify_z0_cosmos3_batch.py      # DataLoader 与 Cosmos3 拼图画布校验（不加载大模型权重）
│   ├── bench_cosmos3_edge.py           # 16GB 显卡推理延迟/显存压测与预测视频保存
│   └── train_z0_cosmos3_lora.sh        # 双卡 47G 4090 LoRA 冒烟与全量微调脚本
├── setup_env.sh            # 一键重建 conda 环境与 LeRobot 依赖
└── requirements.txt        # 已验证环境的完整包版本快照
```

在新机器上通过软链接挂载数据与权重示例：

```bash
mkdir -p raw_datasets/pour_water
ln -s /你的路径/pour_water/2026.10.12 raw_datasets/pour_water/2026.10.12
ln -s /你的路径/pour_water/2026.11.17 raw_datasets/pour_water/2026.11.17
ln -s /你的路径/z0_pour_water_cosmos3 datasets/z0_pour_water_cosmos3
ln -s /你的路径/Cosmos3-Edge pretrained_models/Cosmos3-Edge
```

---

## 2. 环境一键安装

```bash
git clone https://github.com/yxt02/cosmos3-edge-lora.git
cd cosmos3-edge-lora
bash setup_env.sh
conda activate cosmos3_edge
```

已验证环境的完整 118 个依赖包版本锁定记录见 [requirements.txt](./requirements.txt)（Python 3.12.16 + PyTorch 2.15.0 + Diffusers 0.39.0 + PEFT 0.22.0 + Transformers 5.22.2）。

---

## 3. 16GB 显卡推理基准测试（RTX 4080 Super，`chunk_size=32`，三视角）

采用 `bfloat16`、开启 Wan2.2 VAE `tiling/slicing`，并将三视角拼图压至 `256` 档位画布（单视角 `160×288` $\rightarrow$ 合成画布 `256×320`）+ `torch.compile` 后的实测数据：

| 配置预设 | 平均单 Chunk 耗时 | 峰值显存 | 说明 |
| --- | ---: | ---: | --- |
| `steps=30, cfg=3.0`（480 档位，未编译） | 9273.5 ms | 9.04 GiB | 默认仿真级高步数基线 |
| `steps=30, cfg=3.0`（256 档位，已编译） | 2158.6 ms | 8.61 GiB | 压至 256 档位画布 |
| `steps=8, cfg=1.0`（256 档位，已编译） | 316.6 ms | 8.61 GiB | 关闭 CFG 加速采样 |
| `steps=4, cfg=1.0`（256 档位，已编译） | **162.2 ms** | **8.61 GiB** | **可满足 32 步动作块实时闭环推理** |
| `steps=4, cfg=1.0` + VAE 视频解码保存 | 1243.1 ms | 9.21 GiB | 同步解码保存未来脑补视频 `.mp4` |

本地直接运行测速（无需额外路径参数）：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/bench_cosmos3_edge.py --compile
```

---

## 4. 数据集无损转换与校验（LeRobot v2.1 $\rightarrow$ v3.0）

自动读取 `raw_datasets/pour_water/*`，提取实际运动的 **8 维左臂关节 + 夹爪开关**（`left_joint_0..6, left_gripper_0`），将三路相机重排为 `[head, hand_left, hand_right]`（头视在上、左右腕在下），转换为标准 LeRobot v3.0 格式并补算 `meta/stats.json` 中的 `q01`/`q99` 分位数：

```bash
python scripts/prepare_z0_cosmos3_dataset.py
python scripts/verify_z0_cosmos3_batch.py
```

校验输出图像位于 `outputs/verify/train_clip_t0_t32.png`，可用于肉眼确认三视角拼接与时序对齐无误。

---

## 5. 双卡 47G 4090 LoRA 后训练

建议先跑 5 条轨迹、500 步过拟合冒烟测试（约 10 分钟），确认 `video_loss` 与 `action_loss` 正常下降后再启动全量 162 条轨迹训练（16,000 microsteps，Power EMA）：

```bash
# 1. 冒烟测试（5 条轨迹，500 步）
MODE=smoke bash scripts/train_z0_cosmos3_lora.sh

# 2. 全量微调（162 条轨迹，16,000 步）
MODE=full bash scripts/train_z0_cosmos3_lora.sh
```

训练完成后，建议优先使用 `checkpoints/cosmos3_edge_z0_full/checkpoints/*/pretrained_model_ema` 下的 EMA 权重进行评测与真机部署。
