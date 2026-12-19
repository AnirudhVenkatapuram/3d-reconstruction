#!/usr/bin/env python3
"""
Build a camera path JSON for ns-render from a trained nerfacto model.

Reads the transforms.json camera poses and applies the same
dataparser_transforms.json that nerfstudio used during training, so the
camera path is in the model's internal coordinate system.

Usage:
    python build_nerf_camera_path.py \
        --transforms /path/to/transforms.json \
        --dataparser-transforms /path/to/dataparser_transforms.json \
        -o camera_path.json \
        --steps 300 --seconds 30 --path-order spatial
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _rotation_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 0.5 / math.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


def _quat_to_rotation(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = np.dot(q0, q1)
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = min(dot, 1.0)
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)
    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return s0 * q0 + s1 * q1


def _interp_c2w(c2w_a: np.ndarray, c2w_b: np.ndarray, t: float) -> np.ndarray:
    pos = (1 - t) * c2w_a[:3, 3] + t * c2w_b[:3, 3]
    q0 = _rotation_to_quat(c2w_a[:3, :3])
    q1 = _rotation_to_quat(c2w_b[:3, :3])
    q = _slerp(q0, q1, t)
    R = _quat_to_rotation(q)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R
    c2w[:3, 3] = pos
    return c2w


def apply_dataparser_transform(c2ws, transform_3x4, scale):
    T = np.eye(4, dtype=np.float64)
    T[:3, :] = np.array(transform_3x4, dtype=np.float64)
    transformed = []
    for c2w in c2ws:
        new_c2w = T @ c2w
        new_c2w[:3, 3] *= scale
        transformed.append(new_c2w)
    return transformed


def sort_cameras_spatial(
    c2ws: list[np.ndarray],
    spatial_axis: str,
) -> list[np.ndarray]:
    """
    Reorder cameras for a left-to-right style sweep in the horizontal (x-z) plane.

    ``pca`` projects camera centers onto the dominant horizontal axis of the rig
    (good when views run diagonally or along the facade). ``x`` / ``z`` sort by
    world coordinate; ``auto`` picks whichever of x or z has larger spread.
    """
    centers = np.array([c[:3, 3] for c in c2ws])
    n = len(centers)
    if n <= 1:
        return list(c2ws)

    if spatial_axis == "x":
        order = np.argsort(centers[:, 0])
    elif spatial_axis == "z":
        order = np.argsort(centers[:, 2])
    elif spatial_axis == "auto":
        spread_x = float(np.std(centers[:, 0]))
        spread_z = float(np.std(centers[:, 2]))
        key = centers[:, 0] if spread_x >= spread_z else centers[:, 2]
        order = np.argsort(key)
    else:
        xz = centers[:, [0, 2]] - np.mean(centers[:, [0, 2]], axis=0, keepdims=True)
        if np.linalg.norm(xz) > 1e-9:
            _, _, vt = np.linalg.svd(xz, full_matrices=False)
            proj = xz @ vt[0]
        else:
            proj = centers[:, 0]
        order = np.argsort(proj)

    return [c2ws[int(i)] for i in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transforms", type=Path, required=True,
                    help="Nerfstudio transforms.json")
    ap.add_argument("--dataparser-transforms", type=Path, required=True,
                    help="dataparser_transforms.json from nerfstudio training output")
    ap.add_argument("-o", "--output", type=Path, default=Path("camera_path_nerf.json"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=30.0,
                    help="Total clip length in seconds (longer = slower camera motion)")
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument(
        "--path-order",
        choices=["dataset", "spatial"],
        default="spatial",
        help="dataset=original transforms.json order; spatial=left-to-right sweep "
        "using camera positions (default: spatial)",
    )
    ap.add_argument(
        "--spatial-axis",
        choices=["pca", "x", "z", "auto"],
        default="pca",
        help="How to define horizontal order for --path-order spatial (default: pca)",
    )
    args = ap.parse_args()

    data = json.loads(args.transforms.read_text())
    frames = data["frames"]

    dp_data = json.loads(args.dataparser_transforms.read_text())
    transform_3x4 = dp_data["transform"]
    scale = dp_data["scale"]

    raw_c2ws = []
    for fr in frames:
        c2w = np.array(fr["transform_matrix"], dtype=np.float64)
        if c2w.shape == (3, 4):
            c2w = np.vstack([c2w, [0, 0, 0, 1]])
        raw_c2ws.append(c2w)

    c2ws = apply_dataparser_transform(raw_c2ws, transform_3x4, scale)

    if args.path_order == "spatial":
        c2ws = sort_cameras_spatial(c2ws, args.spatial_axis)
        print(f"  Path order: spatial ({args.spatial_axis}) — {len(c2ws)} views")

    h0 = int(frames[0]["h"])
    w0 = int(frames[0]["w"])
    fy = float(frames[0]["fl_y"])

    H = h0 // args.downscale
    W = w0 // args.downscale
    scaled_fy = fy / args.downscale
    fov = float(math.degrees(2.0 * math.atan(H / (2.0 * scaled_fy))))
    aspect = W / H

    n = len(c2ws)
    path_cams = []
    for k in range(args.steps):
        t = k / max(args.steps - 1, 1) * (n - 1)
        i0 = int(t)
        i1 = min(i0 + 1, n - 1)
        frac = t - i0
        c2w = _interp_c2w(c2ws[i0], c2ws[i1], frac)
        path_cams.append({
            "camera_to_world": c2w.flatten().tolist(),
            "fov": fov,
            "aspect": aspect,
        })

    blob = {
        "camera_type": "perspective",
        "render_height": H,
        "render_width": W,
        "seconds": args.seconds,
        "camera_path": path_cams,
    }
    args.output.write_text(json.dumps(blob, indent=2) + "\n")
    print(f"Wrote {args.output}: {len(path_cams)} frames, {args.seconds}s, {W}x{H}")

    centers = np.array([c[:3, 3] for c in c2ws])
    print(f"  Camera range: {centers.min(0)} to {centers.max(0)}")


if __name__ == "__main__":
    main()
