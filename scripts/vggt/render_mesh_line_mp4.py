#!/usr/bin/env python3
"""
Render a flythrough from a triangle mesh using the same ``camera_line_path.json`` as NeRF.

Uses Open3D ``OffscreenRenderer.setup_camera(vertical_field_of_view, center, eye, up)``.
Install: ``pip install open3d``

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
from typing import Any, Dict, List, Tuple


def _o3d():
    try:
        import open3d as o3d

        return o3d
    except ImportError:
        print("pip install open3d", file=sys.stderr)
        sys.exit(1)


def _load_mesh(path: Path, o3d):
    p = str(path)
    m = o3d.io.read_triangle_mesh(p)
    if m.is_empty() and p.lower().endswith(".glb"):
        try:
            tm = o3d.t.io.read_triangle_model(p)
            if hasattr(tm, "triangles") and tm.triangles is not None:
                m = tm.to_legacy()
        except Exception:
            pass
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mesh_path", type=Path)
    ap.add_argument("camera_path_json", type=Path)
    ap.add_argument("-o", type=Path, default=Path("vggt_flythrough.mp4"))
    ap.add_argument("--fps", type=int, default=24)
    args = ap.parse_args()

    o3d = _o3d()
    mesh = _load_mesh(args.mesh_path, o3d)
    if mesh.is_empty():
        print("Failed to load mesh (empty). Try exporting PLY/OBJ from VGGT.", file=sys.stderr)
        sys.exit(1)
    mesh.compute_vertex_normals()

    blob: Dict[str, Any] = json.loads(args.camera_path_json.read_text(encoding="utf-8"))
    H = int(blob["render_height"])
    W = int(blob["render_width"])
    entries: List[Dict[str, Any]] = blob["camera_path"]

    render = o3d.visualization.rendering.OffscreenRenderer(W, H)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    render.scene.add_geometry("mesh", mesh, mat)
    render.scene.set_background([0.05, 0.05, 0.05, 1.0])

    tmp = Path(tempfile.mkdtemp(prefix="vggt_frames_"))
    for i, cam in enumerate(entries):
        import numpy as np

        c2w = np.array(cam["camera_to_world"], dtype=float).reshape(4, 4)
        fov = float(cam["fov"])
        R = c2w[:3, :3]
        eye = c2w[:3, 3].tolist()
        forward = R[:, 2]
        up_cam = -R[:, 1]
        center = (c2w[:3, 3] + forward * 2.0).tolist()
        up = up_cam.tolist()
        render.setup_camera(fov, center, eye, up)
        img = render.render_to_image()
        o3d.io.write_image(str(tmp / f"{i:05d}.png"), img)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(args.fps),
            "-i",
            str(tmp / "%05d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(args.o),
        ],
        check=True,
    )
    print(f"Wrote {args.o} ({len(entries)} frames)")


if __name__ == "__main__":
    main()
