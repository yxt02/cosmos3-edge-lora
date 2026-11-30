#!/usr/bin/env python3
"""Verify one real training clip from a Cosmos3 v3.0 dataset through Cosmos3 processors (no GPU weights needed)."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata, resolve_delta_timestamps
from lerobot.policies.cosmos3.configuration_cosmos3 import Cosmos3EdgeConfig
from lerobot.policies.cosmos3.processor_cosmos3 import make_cosmos3_pre_post_processors
from lerobot.utils.feature_utils import dataset_to_policy_features

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default=str(REPO_ROOT / "datasets/z0_pour_water_cosmos3"))
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "outputs/verify"))
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_meta = LeRobotDatasetMetadata(repo_id=dataset_root.name, root=dataset_root)

    features = dataset_to_policy_features(ds_meta.features)
    output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    input_features = {k: f for k, f in features.items() if k not in output_features}

    cfg = Cosmos3EdgeConfig(
        device="cpu",
        input_features=input_features,
        output_features=output_features,
        fps=float(ds_meta.fps),
        view_size=(160, 288),
        chunk_size=32,
        n_action_steps=16,
        use_state=True,
        idle_state=True,
        domain_id=0,
        view_description=(
            "The top row shows the head camera. "
            "The bottom row shows the left wrist camera on the left and the right wrist camera on the right."
        ),
        action_feature_names=ds_meta.features["action"]["names"],
    )
    cfg.validate_features()

    delta_timestamps = resolve_delta_timestamps(cfg, ds_meta)
    ds = LeRobotDataset(
        repo_id=dataset_root.name,
        root=dataset_root,
        episodes=[0],
        delta_timestamps=delta_timestamps,
    )

    preprocessor, _ = make_cosmos3_pre_post_processors(cfg, dataset_stats=ds_meta.stats)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    processed = preprocessor(batch)
    vid = processed["pixel_values_videos_gen"][0]
    print(
        f"[batch size=2] "
        f"vid_gen={tuple(vid.shape)}, "
        f"grid_thw_gen={tuple(processed['video_grid_thw_gen'][0].tolist())}, "
        f"state={tuple(processed['observation.state'].shape)}, "
        f"action={tuple(processed['action'].shape)}, "
        f"input_ids={tuple(processed['input_ids'].shape)}"
    )

    t0 = ((vid[:, 0].permute(1, 2, 0).cpu().float() + 1.0) * 127.5).clamp(0, 255).byte().numpy()
    t32 = ((vid[:, -1].permute(1, 2, 0).cpu().float() + 1.0) * 127.5).clamp(0, 255).byte().numpy()
    side_by_side = np.concatenate([t0, t32], axis=1)
    out_img = out_dir / "train_clip_t0_t32.png"
    cv2.imwrite(str(out_img), cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
    print(f"Saved training clip t=0 vs t=32 canvas check -> {out_img}")


if __name__ == "__main__":
    main()
