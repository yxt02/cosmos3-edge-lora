#!/usr/bin/env python3
"""Benchmark Cosmos3-Edge VRAM, latency, and predicted video output on a 16GB GPU."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
import lerobot.policies.cosmos3.configuration_cosmos3  # noqa: F401 - register cosmos3_* configs
from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3Policy
from lerobot.policies.cosmos3.processor_cosmos3 import (
    make_cosmos3_pre_post_processors,
    make_cosmos3_pre_post_processors_from_pretrained,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def read_first_frame_chw(video_path: Path) -> torch.Tensor:
    """Read the first frame from an MP4 file as float32 [3, H, W] in [0, 1]."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame from: {video_path}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(frame_rgb).permute(2, 0, 1).contiguous().float() / 255.0


def find_sample_videos(dataset_dir: Path | None) -> list[Path] | None:
    """Locate 3 camera videos from either v2.1 raw_datasets or v3.0 datasets."""
    if dataset_dir is None or not dataset_dir.exists():
        return None
    v21_candidates = [
        dataset_dir / "videos/chunk-000/observation.images.cam2/episode_000000.mp4",
        dataset_dir / "videos/chunk-000/observation.images.cam4/episode_000000.mp4",
        dataset_dir / "videos/chunk-000/observation.images.cam3/episode_000000.mp4",
    ]
    if all(p.exists() for p in v21_candidates):
        return v21_candidates
    v30_candidates = [
        dataset_dir / "videos/observation.images.head/chunk-000/file-000.mp4",
        dataset_dir / "videos/observation.images.hand_left/chunk-000/file-000.mp4",
        dataset_dir / "videos/observation.images.hand_right/chunk-000/file-000.mp4",
    ]
    if all(p.exists() for p in v30_candidates):
        return v30_candidates
    return None


def build_observation(policy: Cosmos3Policy, dataset_dir: Path | None, task_text: str) -> dict:
    """Build one observation dict matching the checkpoint's camera and state contract."""
    cam_keys = list(policy.config.image_features)
    obs: dict = {}

    sample_videos = find_sample_videos(dataset_dir)
    if sample_videos is not None:
        for idx, key in enumerate(cam_keys):
            obs[key] = read_first_frame_chw(sample_videos[idx % len(sample_videos)])
    else:
        for key, feat in policy.config.image_features.items():
            c, h, w = feat.shape
            obs[key] = torch.rand(c, h, w, dtype=torch.float32)

    obs["task"] = task_text
    if "observation.state" in policy.config.input_features:
        state_shape = policy.config.input_features["observation.state"].shape
        obs["observation.state"] = torch.zeros(state_shape, dtype=torch.float32)

    return obs


def save_video_mp4(frames_thwc: np.ndarray, out_path: Path, fps: float = 15.0) -> None:
    """Write [T, H, W, 3] uint8 RGB frames to an MP4 file."""
    t, h, w, _ = frames_thwc.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")
    for i in range(t):
        writer.write(cv2.cvtColor(frames_thwc[i], cv2.COLOR_RGB2BGR))
    writer.release()


def default_checkpoint() -> str:
    local_ckpt = REPO_ROOT / "pretrained_models/Cosmos3-Edge"
    return str(local_ckpt) if local_ckpt.exists() else "lerobot/Cosmos3-Edge"


def default_dataset_dir() -> str:
    for candidate in (
        REPO_ROOT / "datasets/z0_pour_water_cosmos3",
        REPO_ROOT / "raw_datasets/pour_water/2026.11.17",
    ):
        if candidate.exists():
            return str(candidate)
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=default_checkpoint())
    parser.add_argument(
        "--dataset_dir",
        default=default_dataset_dir(),
        help="Optional dataset dir (v3.0 under datasets/ or v2.1 under raw_datasets/) to pull real frames from.",
    )
    parser.add_argument("--task", default="Pick up the french press and pour water into the cup.")
    parser.add_argument("--state_dim", type=int, default=8)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--view_h", type=int, default=160, help="Override view height (0 keeps checkpoint default).")
    parser.add_argument("--view_w", type=int, default=288, help="Override view width (0 keeps checkpoint default).")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on decoder + VAE encoder.")
    parser.add_argument("--repeats", type=int, default=3, help="Timed runs per setting.")
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "outputs/bench"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading config & model: {args.checkpoint} (bfloat16, compile={args.compile})...")
    t0 = time.perf_counter()
    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    config.dtype = torch.bfloat16
    config.device = "cuda"
    config.compile_model = args.compile
    config.save_predicted_video = True

    is_base_ckpt = not config.input_features or not config.output_features
    if is_base_ckpt:
        config.load_action_modules = False
        config.fps = args.fps
        config.input_features = {
            "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)),
            "observation.images.hand_left": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)),
            "observation.images.hand_right": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(args.state_dim,)),
        }
        config.output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(args.state_dim,)),
        }
        config.view_description = (
            "The top row shows the head camera. "
            "The bottom row shows the left wrist camera on the left and the right wrist camera on the right."
        )
    elif config.fps is None:
        config.fps = args.fps

    if args.view_h > 0 and args.view_w > 0:
        config.view_size = (args.view_h, args.view_w)

    torch.cuda.reset_peak_memory_stats()
    policy = Cosmos3Policy.from_pretrained(args.checkpoint, config=config)
    if hasattr(policy.model.network.vae, "enable_tiling"):
        policy.model.network.vae.enable_tiling()
    if hasattr(policy.model.network.vae, "enable_slicing"):
        policy.model.network.vae.enable_slicing()

    if is_base_ckpt:
        preprocessor, _ = make_cosmos3_pre_post_processors(policy.config)
    else:
        preprocessor, _ = make_cosmos3_pre_post_processors_from_pretrained(
            policy.config, args.checkpoint
        )
    load_vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"Loaded in {time.perf_counter() - t0:.1f}s | "
        f"Allocated VRAM: {load_vram_gb:.2f} GiB | "
        f"Cameras: {list(policy.config.image_features)} | "
        f"view_size={policy.config.view_size}, chunk_size={policy.config.chunk_size}"
    )

    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else None
    raw_obs = build_observation(policy, dataset_dir, args.task)
    batch = preprocessor(raw_obs)

    canvas_vid = batch["pixel_values_videos_gen"][0]
    first_canvas = ((canvas_vid[:, 0].permute(1, 2, 0).cpu().float() + 1.0) * 127.5).clamp(0, 255).byte().numpy()
    cv2.imwrite(str(out_dir / "input_canvas.png"), cv2.cvtColor(first_canvas, cv2.COLOR_RGB2BGR))
    print(f"Saved composed canvas check image -> {out_dir / 'input_canvas.png'} (shape={first_canvas.shape})")

    presets = [
        {"name": "steps30_cfg3_novid", "steps": 30, "cfg": 3.0, "save_vid": False},
        {"name": "steps8_cfg1_novid", "steps": 8, "cfg": 1.0, "save_vid": False},
        {"name": "steps4_cfg3_novid", "steps": 4, "cfg": 3.0, "save_vid": False},
        {"name": "steps4_cfg1_novid", "steps": 4, "cfg": 1.0, "save_vid": False},
        {"name": "steps4_cfg1_withvid", "steps": 4, "cfg": 1.0, "save_vid": True},
    ]

    print("\n[2/4] Warmup run (handles compile / CUDA kernel init)...")
    policy.config.num_inference_steps = 4
    policy.config.guidance_scale = 1.0
    policy.config.save_predicted_video = False
    _ = policy.predict_action_chunk(batch)
    torch.cuda.synchronize()

    print("\n[3/4] Running latency & VRAM sweep:")
    for p in presets:
        policy.config.num_inference_steps = p["steps"]
        policy.config.guidance_scale = p["cfg"]
        policy.config.save_predicted_video = p["save_vid"]

        torch.cuda.reset_peak_memory_stats()
        times_ms = []
        actions = None
        frames = None
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            actions = policy.predict_action_chunk(batch)
            if p["save_vid"] and policy.last_predicted_latents is not None:
                torch.cuda.empty_cache()
                frames = policy.decode_predicted_latents(policy.last_predicted_latents)
                policy.last_predicted_latents = None
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - ts) * 1000.0)

        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        avg_ms = sum(times_ms) / len(times_ms)
        print(
            f"  - {p['name']:22s} | avg={avg_ms:7.1f} ms | runs={[round(x, 1) for x in times_ms]} "
            f"| peak_vram={peak_gb:.2f} GiB | action_shape={tuple(actions.shape)}"
        )
        if p["save_vid"] and frames is not None:
            vid_path = out_dir / f"pred_{p['name']}.mp4"
            save_video_mp4(frames.cpu().numpy(), vid_path, fps=policy.config.fps or 15.0)
            print(f"    -> saved decoded video: {vid_path} (frames={tuple(frames.shape)})")

    print("\n[4/4] Done!")


if __name__ == "__main__":
    main()
