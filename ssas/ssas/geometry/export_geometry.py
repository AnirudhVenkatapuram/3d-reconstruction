#!/usr/bin/env python3
"""Write scene_geometry-derived transforms sidecar for a pack."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict


def export_geometry_to_pack(geometry_path: Path, pack_root: Path) -> None:
    pack_root = pack_root.resolve()
    geom = json.loads(geometry_path.read_text(encoding="utf-8"))
    out_path = pack_root / "transforms_mast3r.json"
    tf = json.loads((pack_root / "transforms.json").read_text(encoding="utf-8"))
    by_stem = {Path(str(c["file_path"])).stem: c for c in geom.get("cameras") or []}

    frames = []
    for fr in tf.get("frames") or []:
        stem = Path(str(fr["file_path"])).stem
        new_fr = dict(fr)
        if stem in by_stem and by_stem[stem].get("transform_matrix"):
            new_fr["transform_matrix"] = by_stem[stem]["transform_matrix"]
        new_fr["pose_source"] = geom.get("pose_source", "mast3r")
        frames.append(new_fr)

    bundle: Dict[str, Any] = {k: v for k, v in tf.items() if k != "frames"}
    bundle["frames"] = frames
    bundle["ssas_geometry"] = str(geometry_path)
    out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")

    ply_dir = pack_root / "ssas_init"
    ply_dir.mkdir(parents=True, exist_ok=True)
    pts = geom.get("anchor_points") or []
    ply_path = ply_dir / "anchor_points.ply"
    _write_minimal_ply(ply_path, pts)
    shutil.copy2(geometry_path, pack_root / "scene_geometry.json")
    print(f"Wrote {out_path} and {ply_path} ({len(pts)} points)")


def _write_minimal_ply(path: Path, points: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "end_header",
            "",
        ]
    )
    lines = [header]
    for p in points:
        lines.append(f"{p[0]} {p[1]} {p[2]}")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    args = p.parse_args()
    export_geometry_to_pack(args.geometry, args.pack)


if __name__ == "__main__":
    main()
