#!/usr/bin/env python3
"""
Export VGGT COLMAP-style sparse output to Nerfstudio transforms.json with locked splits.

Reads ``sparse/{cameras,images,points3D}.bin`` from VGGT inference and preserves
train/val/test filename lists from the source locked pack.

Usage:
  python vggt_sparse_to_transforms.py \\
    --pack /scratch/.../t02_v01_s00_input_locked_v2_100 \\
    --sparse /scratch/.../t02_v01_s00_input_locked_v2_100/vggt_bundle/sparse \\
    --output /scratch/.../t02_v01_s00_input_locked_v2_100/pose_exports/vggt_100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Reuse COLMAP export logic (VGGT writes compatible sparse binaries)
from colmap_sparse_to_transforms import export_transforms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--sparse", type=Path, required=True, help="Dir with cameras.bin etc.")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--copy-images", action="store_true")
    args = ap.parse_args()

    export_transforms(
        args.pack,
        args.sparse,
        args.output,
        symlink_images=not args.copy_images,
    )
    # Tag pose source
    tf = args.output / "transforms.json"
    data = json.loads(tf.read_text(encoding="utf-8"))
    data["pose_source"] = "vggt_feedforward"
    tf.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"pose_source=vggt_feedforward -> {tf}")


if __name__ == "__main__":
    main()
