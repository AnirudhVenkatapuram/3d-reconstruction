#!/usr/bin/env python3
"""Build a smaller Nerfstudio pack (subset of frames) for stress tests."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _camera_center_from_c2w(M: List[List[float]]) -> np.ndarray:
    R = np.array(M, dtype=np.float64)[:3, :3]
    t = np.array(M, dtype=np.float64)[:3, 3]
    return -R.T @ t


def _hemisphere_mask(centers: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    return centers @ axis >= 0


def subset_frames(
    frames: List[Dict[str, Any]],
    fraction: float,
    max_frames: int | None,
    seed: int,
    hemisphere: str | None,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    idx = list(range(len(frames)))
    if hemisphere:
        centers = np.stack([_camera_center_from_c2w(f["transform_matrix"]) for f in frames])
        mean_c = centers.mean(axis=0)
        if hemisphere.lower() == "north":
            mask = _hemisphere_mask(centers - mean_c, np.array([0.0, 1.0, 0.0]))
        elif hemisphere.lower() == "up":
            mask = _hemisphere_mask(centers - mean_c, np.array([0.0, 0.0, 1.0]))
        else:
            raise ValueError("hemisphere must be 'north' or 'up' (simple demos only)")
        idx = [i for i in idx if mask[i]]
    rng.shuffle(idx)
    k = max(1, int(math.ceil(len(idx) * fraction)))
    idx = idx[:k]
    if max_frames is not None:
        idx = idx[: max_frames]
    idx.sort()
    return [frames[i] for i in idx]


def copy_pack(src_dir: Path, dst_dir: Path, new_frames: List[Dict[str, Any]], transforms: Dict[str, Any]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "images").mkdir(exist_ok=True)
    for fr in new_frames:
        name = Path(fr["file_path"]).name
        s = src_dir / "images" / name
        d = dst_dir / "images" / name
        if not s.is_file():
            raise FileNotFoundError(s)
        shutil.copy2(s, d)
    out = {k: v for k, v in transforms.items() if k != "frames"}
    out["frames"] = new_frames
    (dst_dir / "transforms.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack_dir", type=Path, help="Nerfstudio export with images/ + transforms.json")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--fraction", type=float, default=1.0, help="Fraction of frames after optional hemisphere filter")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hemisphere", choices=("north", "up"), default=None)
    args = ap.parse_args()

    data = json.loads((args.pack_dir / "transforms.json").read_text(encoding="utf-8"))
    frames = data["frames"]
    sub = subset_frames(frames, args.fraction, args.max_frames, args.seed, args.hemisphere)
    copy_pack(args.pack_dir, args.out, sub, data)
    print(f"Wrote {args.out} with {len(sub)} frames")


if __name__ == "__main__":
    main()
