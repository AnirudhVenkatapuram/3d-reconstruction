#!/usr/bin/env python3
"""Fuse MASt3R pair outputs into scene_geometry.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _weighted_procrustes(
    src: np.ndarray, dst: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """R, t such that dst ~ R @ src + t (row vectors)."""
    w = weights / (weights.sum() + 1e-8)
    cs = (w[:, None] * src).sum(axis=0)
    cd = (w[:, None] * dst).sum(axis=0)
    src_c = src - cs
    dst_c = dst - cd
    h = (w[:, None] * src_c).T @ dst_c
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = cd - cs @ r.T
    return r, t


def fuse_pairs(pairs_dir: Path, pack_root: Path) -> Dict[str, Any]:
    pairs_dir = pairs_dir.resolve()
    pack_root = pack_root.resolve()
    tf = json.loads((pack_root / "transforms.json").read_text(encoding="utf-8"))
    frames = {Path(str(f["file_path"])).stem: f for f in tf.get("frames") or []}

    # Accumulate world points per view stem from chained alignments
    world_pts: Dict[str, List[np.ndarray]] = {s: [] for s in frames}
    conf_sum: Dict[str, float] = {s: 0.0 for s in frames}

    for pf in sorted(pairs_dir.glob("*.json")):
        data = json.loads(pf.read_text(encoding="utf-8"))
        if data.get("stub") or data.get("note", "").startswith("placeholder"):
            sa, sb = data["i"], data["j"]
            pi = np.asarray(data.get("points_i", []), dtype=np.float64)
            if pi.size:
                world_pts[sa].append(pi)
                world_pts[sb].append(np.asarray(data.get("points_j", pi), dtype=np.float64))
            continue
        sa, sb = data["i"], data["j"]
        pi = np.asarray(data["points_i"], dtype=np.float64)
        pj = np.asarray(data["points_j"], dtype=np.float64)
        w = np.asarray(data.get("weights", np.ones(len(pi))), dtype=np.float64)
        mean_conf = float(data.get("confidence_mean", w.mean()))
        if mean_conf < 0.05 or len(pi) < 3:
            continue
        r, t = _weighted_procrustes(pi, pj, w)
        aligned_i = pi @ r.T + t
        world_pts[sa].append(aligned_i)
        world_pts[sb].append(pj)
        conf_sum[sa] += mean_conf
        conf_sum[sb] += mean_conf

    anchor_pts: List[List[float]] = []
    for stem, chunks in world_pts.items():
        if not chunks:
            continue
        cat = np.concatenate(chunks, axis=0)
        # subsample
        step = max(1, len(cat) // 500)
        for p in cat[::step]:
            anchor_pts.append(p.tolist())

    cameras = []
    for stem, fr in frames.items():
        cameras.append(
            {
                "stem": stem,
                "file_path": fr.get("file_path"),
                "transform_matrix": fr.get("transform_matrix"),
                "wriva_type": fr.get("wriva_type"),
                "confidence": conf_sum.get(stem, 0.0),
            }
        )

    return {
        "version": "ssas_scene_geometry_v1",
        "n_cameras": len(cameras),
        "n_anchor_points": len(anchor_pts),
        "cameras": cameras,
        "anchor_points": anchor_pts,
        "pose_source": "mast3r_procrustes",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs-dir", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    geom = fuse_pairs(args.pairs_dir, args.pack)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(geom, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote scene_geometry.json: {geom['n_cameras']} cameras, {geom['n_anchor_points']} points")


if __name__ == "__main__":
    main()
