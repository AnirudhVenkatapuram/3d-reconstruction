#!/usr/bin/env python3
"""
Build a camera_line_path.json from a VGGT COLMAP sparse reconstruction,
using VGGT's own estimated camera poses (not NeRF's coordinate system).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pycolmap


def _normalize(v):
    n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def _look_at_c2w(eye, target, up):
    forward = _normalize(target - eye)
    right = _normalize(np.cross(forward, up))
    new_up = np.cross(right, forward)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = -new_up
    c2w[:3, 2] = forward
    c2w[:3, 3] = eye
    return c2w


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sparse_dir", type=Path, help="COLMAP sparse dir from VGGT")
    ap.add_argument("-o", "--output", type=Path, default=Path("vggt_camera_path.json"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--render-height", type=int, default=720)
    ap.add_argument("--render-width", type=int, default=960)
    args = ap.parse_args()

    recon = pycolmap.Reconstruction(str(args.sparse_dir))

    positions = []
    ups = []
    for img_id in sorted(recon.images.keys()):
        img = recon.images[img_id]
        w2c = np.eye(4)
        w2c[:3, :] = np.array(img.cam_from_world.matrix())
        c2w = np.linalg.inv(w2c)
        positions.append(c2w[:3, 3])
        ups.append(-c2w[:3, 1])

    positions = np.array(positions)
    mean_up = _normalize(np.mean(ups, axis=0))

    pts = np.array([recon.points3D[pid].xyz for pid in recon.points3D])
    centroid = pts.mean(0)

    p0 = positions[0]
    p1 = positions[-1]

    H, W = args.render_height, args.render_width
    cam0 = recon.cameras[sorted(recon.cameras.keys())[0]]
    focal = cam0.mean_focal_length()
    scale = H / cam0.height
    fy_scaled = focal * scale
    fov = math.degrees(2.0 * math.atan(H / (2.0 * fy_scaled)))

    cams = []
    for k in range(args.steps):
        t = k / max(args.steps - 1, 1)
        pos = (1 - t) * p0 + t * p1
        c2w = _look_at_c2w(pos, centroid, mean_up)
        cams.append({
            "camera_to_world": c2w.flatten().tolist(),
            "fov": fov,
            "aspect": W / H,
        })

    blob = {
        "camera_type": "perspective",
        "render_height": H,
        "render_width": W,
        "seconds": args.seconds,
        "camera_path": cams,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(blob, indent=2) + "\n")
    print(f"Wrote {args.output} ({len(cams)} cameras, line through VGGT poses 0→{len(positions)-1})")
    print(f"  centroid={centroid}, p0={p0}, p1={p1}")


if __name__ == "__main__":
    main()
