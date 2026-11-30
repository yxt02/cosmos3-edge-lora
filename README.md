# cosmos3-edge-lora

基于 Hugging Face **LeRobot**（`0.7.1`，commit `e5be0c16b`）整理的 **Cosmos3-Edge（4.6B 世界动作模型）** 完整流程，涵盖 **v2.1 $\rightarrow$ v3.0 数据集准备、双卡 47G 微调（1.4B 生成通路全量微调 & LoRA 对比）、16GB 消费级显卡推理加速优化与预测视频可视化**。

---

## 1. 仓库目录结构（统一相对路径 + 软链接管理）

所有脚本均自动相对于仓库根目录解析默认路径。只需将真实数据、权重文件放入或软链接到对应预设目录即可（所有数据、权重、训练产出均已在 `.gitignore` 中屏蔽，不会误传至 GitHub）：

```text
cosmos3-edge-lora/
├── raw_datasets/           # 原始 v2.1 数据集（如 raw_datasets/pour_water/{2026.10.12,2026.11.17}）
├── datasets/               # 转换后的 v3.0 数据集（默认读取 datasets/z0_pour_water_cosmos3）
├── pretrained_models/      # 本地预训练底座权重（可选 pretrained_models/Cosmos3-Edge；未放时自动走 Hub）
├── checkpoints/            # 训练输出检查点（LoRA 与 1.4B Full Tune 各自独立目录）
├── outputs/                # 推理测速与拼图检查结果（outputs/bench、outputs/verify）
├── scripts/
│   ├── prepare_z0_cosmos3_dataset.py   # 多数据集合并、切片前 8 维并转 v3.0 + 计算 q01/q99
│   ├── verify_z0_cosmos3_batch.py      # DataLoader 与 Cosmos3 拼图画布校验（不加载大模型权重）
│   ├── bench_cosmos3_edge.py           # 16GB 显卡推理延迟/显存压测与预测视频保存
│   ├── train_z0_cosmos3_full.sh        # 双卡 47G 生成通路全量微调（1.4B，推荐跨本体任务）
│   └── train_z0_cosmos3_lora.sh        # 双卡 47G LoRA 微调（已关闭梯度检查点以拉满吞吐）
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

## 5. 双卡 47G 4090 后训练（1.4B 生成通路全量微调 vs LoRA）

### 方案对比与选择建议

| 方案 | 可训参数 | 适用场景 | 关键配置 |
| --- | --- | --- | --- |
| **生成通路全量微调**（`train_z0_cosmos3_full.sh`，推荐） | **~1.4B**（解冻全部 28 层 `gen` 流注意力/MLP、`vae2llm/llm2vae` 与动作投影；冻结理解通路与视觉编码器） | **跨本体/新视角迁移**（如 Franka $\rightarrow$ Z0 灵巧手），需同时重塑新本体的物理视频动力学与动作策略 | `lr=5e-5`, `weight_decay=0.05`, `batch_size=16`, `grad_accum=2`, Power EMA |
| **LoRA 微调**（`train_z0_cosmos3_lora.sh`） | LoRA `r=16`（`q/k/v/o_proj_gen`）+ 全量动作投影 | 轻量基线对照、同本体换任务或极小样本防过拟合（已默认设 `GRAD_CKPT=false` 以充分利用 47G 显存提速） | `lr=5e-4`, `batch_size=12`, `grad_accum=2`, Power EMA |

### 启动命令（均先跑 5 轨迹 500 步冒烟，再跑全量 162 轨迹）

```bash
# 1. 生成通路全量微调（1.4B，推荐）
MODE=smoke bash scripts/train_z0_cosmos3_full.sh
MODE=full  bash scripts/train_z0_cosmos3_full.sh

# 2. LoRA 微调（可选对照基线）
MODE=smoke bash scripts/train_z0_cosmos3_lora.sh
MODE=full  bash scripts/train_z0_cosmos3_lora.sh
```

*(支持通过环境变量覆盖硬件参数，例如 `BATCH_SIZE=20 GRAD_ACCUM=1 MODE=full bash scripts/train_z0_cosmos3_full.sh` 或 `GRAD_CKPT=true` 省显存。)*

训练完成后，建议优先使用 `checkpoints/*/checkpoints/*/pretrained_model_ema` 下的 EMA 权重进行评测与真机部署。
