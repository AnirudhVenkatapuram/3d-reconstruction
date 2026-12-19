#!/usr/bin/env python3
"""
Render a flythrough from a PLY point cloud using the same ``camera_line_path.json`` as NeRF.

Uses matplotlib for headless rendering (no OpenGL/EGL required).

Example:
  python render_mesh_line_mp4.py scene.ply camera_line_path.json -o vggt_line.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _load_ply_points(path: Path):
    """Load PLY via Open3D or trimesh, return (N,3) xyz and (N,3) rgb 0-1."""
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(str(path))
        if not pcd.is_empty():
            xyz = np.asarray(pcd.points)
            rgb = np.asarray(pcd.colors) if pcd.has_colors() else np.ones_like(xyz) * 0.7
            return xyz, rgb
    except ImportError:
        pass
    try:
        import trimesh
        cloud = trimesh.load(str(path))
        if hasattr(cloud, "vertices"):
            xyz = np.asarray(cloud.vertices)
            if hasattr(cloud, "colors") and cloud.colors is not None:
                rgb = np.asarray(cloud.colors)[:, :3] / 255.0
            else:
                rgb = np.ones_like(xyz) * 0.7
            return xyz, rgb
    except ImportError:
        pass
    print("Install open3d or trimesh to load PLY files", file=sys.stderr)
    sys.exit(1)


def _project_points(xyz, c2w, fov_deg, W, H):
    """Project 3D points to 2D pixel coords given c2w matrix and vertical FOV."""
    w2c = np.linalg.inv(c2w)
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    cam_pts = (R @ xyz.T).T + t

    fy = (H / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    fx = fy
    cx, cy = W / 2.0, H / 2.0

    z = cam_pts[:, 2]
    valid = z > 0.01
    u = np.full(len(z), -1.0)
    v = np.full(len(z), -1.0)
    u[valid] = fx * cam_pts[valid, 0] / z[valid] + cx
    v[valid] = fy * cam_pts[valid, 1] / z[valid] + cy

    return u, v, z, valid


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mesh_path", type=Path)
    ap.add_argument("camera_path_json", type=Path)
    ap.add_argument("-o", type=Path, default=Path("vggt_flythrough.mp4"))
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--max-points", type=int, default=100000,
                    help="Max points to render per frame for speed")
    args = ap.parse_args()

    xyz, rgb = _load_ply_points(args.mesh_path)
    print(f"Loaded {len(xyz)} points from {args.mesh_path}")

    if len(xyz) > args.max_points:
        idx = np.random.default_rng(42).choice(len(xyz), args.max_points, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]

    blob: Dict[str, Any] = json.loads(args.camera_path_json.read_text(encoding="utf-8"))
    H = int(blob["render_height"])
    W = int(blob["render_width"])
    entries: List[Dict[str, Any]] = blob["camera_path"]

    render_h, render_w = 720, int(720 * W / H)
    dpi = 100
    fig_w, fig_h = render_w / dpi, render_h / dpi

    tmp = Path(tempfile.mkdtemp(prefix="vggt_frames_"))
    for i, cam in enumerate(entries):
        c2w = np.array(cam["camera_to_world"], dtype=float).reshape(4, 4)
        fov = float(cam["fov"])

        u, v, z, valid = _project_points(xyz, c2w, fov, render_w, render_h)

        in_frame = valid & (u >= 0) & (u < render_w) & (v >= 0) & (v < render_h)
        if in_frame.sum() == 0:
            fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=dpi)
            ax.set_facecolor("black")
            ax.set_xlim(0, render_w)
            ax.set_ylim(render_h, 0)
            ax.axis("off")
            fig.savefig(str(tmp / f"{i:05d}.png"), bbox_inches="tight",
                        pad_inches=0, facecolor="black")
            plt.close(fig)
            continue

        depth = z[in_frame]
        depth_order = np.argsort(-depth)

        fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=dpi)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.set_facecolor("black")
        ax.scatter(
            u[in_frame][depth_order],
            v[in_frame][depth_order],
            c=rgb[in_frame][depth_order],
            s=0.3, marker=".", linewidths=0,
        )
        ax.set_xlim(0, render_w)
        ax.set_ylim(render_h, 0)
        ax.axis("off")
        fig.savefig(str(tmp / f"{i:05d}.png"), bbox_inches="tight",
                    pad_inches=0, facecolor="black", dpi=dpi)
        plt.close(fig)

        if (i + 1) % 20 == 0:
            print(f"  rendered {i + 1}/{len(entries)} frames")

    print(f"Encoding MP4...")
    args.o.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", str(args.fps),
            "-i", str(tmp / "%05d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(args.o),
        ],
        check=True,
    )
    print(f"Wrote {args.o} ({len(entries)} frames)")


if __name__ == "__main__":
    main()
