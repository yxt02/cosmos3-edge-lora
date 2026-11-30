#!/usr/bin/env python3
"""Merge Z0 pour_water LeRobot v2.1 datasets (8D left arm + gripper) into a single v3.0 dataset for Cosmos3."""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.datasets.io_utils import load_stats, write_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent


CHANNEL_NAMES_8D = [
    "left_joint_0",
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_joint_5",
    "left_joint_6",
    "left_gripper_0",
]

CAM_MAP = [
    ("observation.images.cam2", "observation.images.head"),
    ("observation.images.cam4", "observation.images.hand_left"),
    ("observation.images.cam3", "observation.images.hand_right"),
]


def slice_8d_list(col_series: pd.Series, dim: int) -> list[list[float]]:
    arr = np.stack(col_series.to_numpy())[:, :dim].astype(np.float32)
    return arr.tolist()


def build_merged_v21_staging(src_dirs: list[Path], stage_dir: Path, action_dim: int = 8) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "meta").mkdir(parents=True, exist_ok=True)
    (stage_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    for _, new_cam in CAM_MAP:
        (stage_dir / "videos" / "chunk-000" / new_cam).mkdir(parents=True, exist_ok=True)

    base_info = json.loads((src_dirs[0] / "meta/info.json").read_text())
    src_feats = base_info["features"]

    new_feats: dict = {}
    for old_cam, new_cam in CAM_MAP:
        new_feats[new_cam] = src_feats[old_cam]

    new_feats["observation.state"] = {
        "dtype": "float32",
        "shape": [action_dim],
        "names": CHANNEL_NAMES_8D[:action_dim],
    }
    new_feats["action"] = {
        "dtype": "float32",
        "shape": [action_dim],
        "names": CHANNEL_NAMES_8D[:action_dim],
    }
    for k in ("episode_index", "frame_index", "timestamp", "index", "task_index"):
        new_feats[k] = src_feats[k]

    task_to_new_idx: dict[str, int] = {}
    tasks_list: list[dict] = []

    new_ep_idx = 0
    global_frame_idx = 0
    episodes_out: list[str] = []
    episodes_stats_out: list[str] = []

    for src_dir in src_dirs:
        print(f"  Reading source dataset: {src_dir}")
        src_tasks = {}
        with open(src_dir / "meta/tasks.jsonl", "r") as f:
            for line in f:
                t = json.loads(line)
                src_tasks[t["task_index"]] = t["task"]
                if t["task"] not in task_to_new_idx:
                    idx = len(task_to_new_idx)
                    task_to_new_idx[t["task"]] = idx
                    tasks_list.append({"task_index": idx, "task": t["task"]})

        ep_meta_map = {}
        with open(src_dir / "meta/episodes.jsonl", "r") as f:
            for line in f:
                e = json.loads(line)
                ep_meta_map[e["episode_index"]] = e

        ep_stats_map = {}
        with open(src_dir / "meta/episodes_stats.jsonl", "r") as f:
            for line in f:
                s = json.loads(line)
                ep_stats_map[s["episode_index"]] = s["stats"]

        for old_ep_idx in sorted(ep_meta_map.keys()):
            ep_chunk = old_ep_idx // 1000
            pq_path = src_dir / f"data/chunk-{ep_chunk:03d}/episode_{old_ep_idx:06d}.parquet"
            df = pd.read_parquet(pq_path)
            n_frames = len(df)

            old_task_idx = int(df["task_index"].iloc[0])
            new_task_idx = task_to_new_idx[src_tasks[old_task_idx]]

            out_df = pd.DataFrame(
                {
                    "observation.state": slice_8d_list(df["observation.joint_positions"], action_dim),
                    "action": slice_8d_list(df["action.joint_positions"], action_dim),
                    "episode_index": np.full(n_frames, new_ep_idx, dtype=np.int64),
                    "frame_index": np.arange(n_frames, dtype=np.int64),
                    "timestamp": df["timestamp"].astype(np.float32),
                    "index": np.arange(global_frame_idx, global_frame_idx + n_frames, dtype=np.int64),
                    "task_index": np.full(n_frames, new_task_idx, dtype=np.int64),
                }
            )
            out_chunk = new_ep_idx // 1000
            out_pq_dir = stage_dir / f"data/chunk-{out_chunk:03d}"
            out_pq_dir.mkdir(parents=True, exist_ok=True)
            out_df.to_parquet(out_pq_dir / f"episode_{new_ep_idx:06d}.parquet", index=False)

            for old_cam, new_cam in CAM_MAP:
                src_vid = src_dir / f"videos/chunk-{ep_chunk:03d}/{old_cam}/episode_{old_ep_idx:06d}.mp4"
                dst_vid_dir = stage_dir / f"videos/chunk-{out_chunk:03d}/{new_cam}"
                dst_vid_dir.mkdir(parents=True, exist_ok=True)
                os.symlink(src_vid.resolve(), dst_vid_dir / f"episode_{new_ep_idx:06d}.mp4")

            ep_m = dict(ep_meta_map[old_ep_idx])
            ep_m["episode_index"] = new_ep_idx
            ep_m["length"] = n_frames
            episodes_out.append(json.dumps(ep_m))

            old_stats = ep_stats_map[old_ep_idx]
            new_stats = {}
            for old_cam, new_cam in CAM_MAP:
                new_stats[new_cam] = old_stats[old_cam]
            for old_k, new_k in (
                ("observation.joint_positions", "observation.state"),
                ("action.joint_positions", "action"),
            ):
                s = old_stats[old_k]
                new_stats[new_k] = {
                    "min": s["min"][:action_dim],
                    "max": s["max"][:action_dim],
                    "mean": s["mean"][:action_dim],
                    "std": s["std"][:action_dim],
                    "count": s["count"],
                }
            new_stats["episode_index"] = {
                "min": [new_ep_idx],
                "max": [new_ep_idx],
                "mean": [float(new_ep_idx)],
                "std": [0.0],
                "count": [n_frames],
            }
            new_stats["frame_index"] = old_stats["frame_index"]
            new_stats["timestamp"] = old_stats["timestamp"]
            idx_vals = np.arange(global_frame_idx, global_frame_idx + n_frames, dtype=np.float64)
            new_stats["index"] = {
                "min": [int(idx_vals[0])],
                "max": [int(idx_vals[-1])],
                "mean": [float(idx_vals.mean())],
                "std": [float(idx_vals.std())],
                "count": [n_frames],
            }
            new_stats["task_index"] = {
                "min": [new_task_idx],
                "max": [new_task_idx],
                "mean": [float(new_task_idx)],
                "std": [0.0],
                "count": [n_frames],
            }
            episodes_stats_out.append(json.dumps({"episode_index": new_ep_idx, "stats": new_stats}))

            new_ep_idx += 1
            global_frame_idx += n_frames

    new_info = dict(base_info)
    new_info["total_episodes"] = new_ep_idx
    new_info["total_frames"] = global_frame_idx
    new_info["total_tasks"] = len(tasks_list)
    new_info["total_videos"] = new_ep_idx * len(CAM_MAP)
    new_info["total_chunks"] = (new_ep_idx - 1) // 1000 + 1
    new_info["splits"] = {"train": f"0:{new_ep_idx}"}
    new_info["features"] = new_feats

    (stage_dir / "meta/info.json").write_text(json.dumps(new_info, indent=2) + "\n")
    (stage_dir / "meta/tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks_list) + "\n")
    (stage_dir / "meta/episodes.jsonl").write_text("\n".join(episodes_out) + "\n")
    (stage_dir / "meta/episodes_stats.jsonl").write_text("\n".join(episodes_stats_out) + "\n")
    print(f"  Merged staging ready: episodes={new_ep_idx}, frames={global_frame_idx}")


def add_quantiles_to_v30_stats(v30_dir: Path) -> None:
    """Compute exact q01 and q99 for observation.state and action across all v3.0 parquets."""
    pq_files = sorted((v30_dir / "data").glob("*/*.parquet"))
    state_chunks = []
    action_chunks = []
    for f in pq_files:
        df = pd.read_parquet(f, columns=["observation.state", "action"])
        state_chunks.append(np.stack(df["observation.state"].to_numpy()).astype(np.float32))
        action_chunks.append(np.stack(df["action"].to_numpy()).astype(np.float32))

    states = np.concatenate(state_chunks, axis=0)
    actions = np.concatenate(action_chunks, axis=0)

    stats = load_stats(v30_dir)
    assert stats is not None, f"Missing stats.json in {v30_dir}"
    stats["observation.state"]["q01"] = np.quantile(states, 0.01, axis=0)
    stats["observation.state"]["q99"] = np.quantile(states, 0.99, axis=0)
    stats["action"]["q01"] = np.quantile(actions, 0.01, axis=0)
    stats["action"]["q99"] = np.quantile(actions, 0.99, axis=0)
    write_stats(stats, v30_dir)


def default_src_dirs() -> list[str]:
    raw_root = REPO_ROOT / "raw_datasets/pour_water"
    if raw_root.exists():
        found = sorted(str(p) for p in raw_root.iterdir() if (p / "meta/info.json").exists())
        if found:
            return found
    return [
        str(REPO_ROOT / "raw_datasets/pour_water/2026.10.12"),
        str(REPO_ROOT / "raw_datasets/pour_water/2026.11.17"),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src_dirs",
        nargs="+",
        default=default_src_dirs(),
        help="One or more LeRobot v2.1 source dataset directories to merge (defaults to raw_datasets/pour_water/*).",
    )
    parser.add_argument(
        "--out_dir",
        default=str(REPO_ROOT / "datasets/z0_pour_water_cosmos3"),
    )
    parser.add_argument("--action_dim", type=int, default=8)
    args = parser.parse_args()

    src_dirs = [Path(p) for p in args.src_dirs]
    out_dir = Path(args.out_dir)
    stage_dir = out_dir.parent / f"{out_dir.name}_staging_v21"

    print(f"[1/4] Merging {len(src_dirs)} datasets ({args.action_dim}D left arm + gripper)...")
    build_merged_v21_staging(src_dirs, stage_dir, action_dim=args.action_dim)

    print("[2/4] Converting v2.1 -> v3.0 via LeRobot official converter...")
    convert_dataset(
        repo_id=out_dir.name,
        root=stage_dir,
        push_to_hub=False,
        force_conversion=True,
    )
    old_backup = stage_dir.parent / f"{stage_dir.name}_old"
    if old_backup.exists():
        shutil.rmtree(old_backup)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.move(str(stage_dir), str(out_dir))

    print("[3/4] Computing q01/q99 quantiles in meta/stats.json...")
    add_quantiles_to_v30_stats(out_dir)

    print("[4/4] Verifying LeRobotDataset v3.0 load...")
    ds = LeRobotDataset(repo_id=out_dir.name, root=out_dir)
    sample = ds[0]
    print(
        f"Verified v3.0 dataset! frames={len(ds)}, episodes={ds.num_episodes}, fps={ds.fps}, "
        f"cameras={ds.meta.camera_keys}, state_shape={tuple(sample['observation.state'].shape)}, "
        f"action_shape={tuple(sample['action'].shape)}"
    )


if __name__ == "__main__":
    main()
