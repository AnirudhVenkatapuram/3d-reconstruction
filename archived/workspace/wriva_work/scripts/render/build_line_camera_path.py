#!/usr/bin/env python3
"""
Build a Nerfstudio ``camera_path`` JSON (for ``ns-render camera-path``) that moves
in a straight line between two training cameras (by frame index) and looks at the
scene centroid (mean camera center). Output matches keys expected by
``nerfstudio.cameras.camera_paths.get_path_from_json``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _viewmatrix(lookat: np.ndarray, up: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Camera-to-world 4x4; OpenCV camera: +X right, +Y down, +Z forward in camera frame."""
    vec2 = _normalize(lookat)
    vec1_avg = _normalize(up)
    vec0 = _normalize(np.cross(vec1_avg, vec2))
    vec1 = _normalize(np.cross(vec2, vec0))
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = vec0
    c2w[:3, 1] = vec1
    c2w[:3, 2] = vec2
    c2w[:3, 3] = pos
    return c2w


def _cam_center_c2w(T: List[List[float]]) -> np.ndarray:
    M = np.array(T, dtype=np.float64)
    R, t = M[:3, :3], M[:3, 3]
    return -R.T @ t


def _mean_world_up_from_frames(frames: List[Dict[str, Any]]) -> np.ndarray:
    ups = []
    for fr in frames:
        M = np.array(fr["transform_matrix"], dtype=np.float64)
        R = M[:3, :3]
        downs = R[:, 1]
        ups.append(-downs)
    u = np.mean(np.stack(ups, axis=0), axis=0)
    return _normalize(u)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("transforms_json", type=Path, help="Nerfstudio transforms.json")
    ap.add_argument("-o", "--output", type=Path, default=Path("camera_line_path.json"))
    ap.add_argument("--start-i", type=int, default=0, help="Start frame index")
    ap.add_argument("--end-i", type=int, default=-1, help="End frame index (-1 = last)")
    ap.add_argument("--steps", type=int, default=120, help="Number of key poses along the segment")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument(
        "--height", type=int, default=0, help="Render height (0 = use frame h)"
    )
    ap.add_argument("--width", type=int, default=0, help="Render width (0 = use frame w)")
    args = ap.parse_args()

    data = json.loads(args.transforms_json.read_text(encoding="utf-8"))
    frames: List[Dict[str, Any]] = data["frames"]
    n = len(frames)
    end = args.end_i if args.end_i >= 0 else n - 1
    start = max(0, min(args.start_i, n - 1))
    end = max(0, min(end, n - 1))

    centers = np.stack([_cam_center_c2w(f["transform_matrix"]) for f in frames])
    centroid = centers.mean(axis=0)
    world_up = _mean_world_up_from_frames(frames)

    p0 = centers[start]
    p1 = centers[end]
    h0 = int(frames[0]["h"])
    w0 = int(frames[0]["w"])
    fy = float(frames[0]["fl_y"])
    H = args.height or h0
    W = args.width or w0
    # Vertical FOV from pinhole: tan(fov/2) = (h/2) / fy
    fov = float(math.degrees(2.0 * math.atan(h0 / (2.0 * fy))))
    aspect = W / H

    cams: List[Dict[str, Any]] = []
    for k in range(args.steps):
        t = k / max(args.steps - 1, 1)
        pos = (1 - t) * p0 + t * p1
        look = centroid - pos
        c2w = _viewmatrix(look, world_up, pos)
        cams.append(
            {
                "camera_to_world": c2w.flatten().tolist(),
                "fov": fov,
                "aspect": aspect,
            }
        )

    blob: Dict[str, Any] = {
        "camera_type": "perspective",
        "render_height": H,
        "render_width": W,
        "seconds": args.seconds,
        "camera_path": cams,
    }
    args.output.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {len(cams)} cameras (line {start}→{end})")


if __name__ == "__main__":
    main()
