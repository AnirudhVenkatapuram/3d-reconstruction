#!/usr/bin/env python3
"""
Export COLMAP sparse reconstruction + locked split lists to Nerfstudio ``transforms.json``.

Preserves ``train_filenames`` / ``val_filenames`` / ``test_filenames`` from the source
pack, **filtered to images with COLMAP poses**, so Nerfstudio training does not
reference unregistered views.

Also writes:
  - ``sparse_pc.ply`` — COLMAP 3D points for splatfacto init
  - ``colmap_pose_qc.json`` — registration counts + Procrustes pose error vs WRIVA

Usage:
  python colmap_sparse_to_transforms.py \\
    --pack /scratch/.../t02_v01_s00_input_locked_v2_100 \\
    --sparse /scratch/.../colmap_sfm_locked/sparse/0 \\
    --output /scratch/.../pose_exports/colmap_100
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import pycolmap
except ImportError as exc:
    raise SystemExit("pycolmap required") from exc


def load_split_filenames(pack_dir: Path) -> Tuple[List[str], List[str], List[str]]:
    merged = json.loads((pack_dir / "transforms.json").read_text(encoding="utf-8"))
    return (
        list(merged.get("train_filenames", [])),
        list(merged.get("val_filenames", [])),
        list(merged.get("test_filenames", [])),
    )


def _stem(name: str) -> str:
    return Path(name).stem


def _filter_split_lists(
    train_f: List[str],
    val_f: List[str],
    test_f: List[str],
    exported_names: Set[str],
) -> Tuple[List[str], List[str], List[str], Dict[str, List[str]]]:
    """Keep only filenames that have COLMAP poses in the exported frames."""
    exported_by_stem = {_stem(name): name for name in exported_names}
    dropped: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    def _filter_one(split: str, filenames: List[str]) -> List[str]:
        kept: List[str] = []
        for fn in filenames:
            name = Path(fn).name
            stem = _stem(name)
            if name in exported_names:
                kept.append(fn)
            elif stem in exported_by_stem:
                kept.append(f"images/{exported_by_stem[stem]}")
            else:
                dropped[split].append(fn)
        return kept

    return (
        _filter_one("train", train_f),
        _filter_one("val", val_f),
        _filter_one("test", test_f),
        dropped,
    )


def _w2c_to_nerfstudio_c2w(w2c: np.ndarray) -> np.ndarray:
    """COLMAP world-to-camera 4x4 -> Nerfstudio camera-to-world (OpenGL convention)."""
    c2w = np.linalg.inv(w2c)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return c2w @ flip


def _frame_c2w(fr: Dict[str, Any]) -> np.ndarray:
    return np.asarray(fr["transform_matrix"], dtype=np.float64)


def _camera_center(c2w: np.ndarray) -> np.ndarray:
    return c2w[:3, 3].copy()


def procrustes_align(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Similarity alignment src->dst. Returns (scale, R, t) with dst ≈ scale*R@src + t."""
    assert src.shape == dst.shape and src.ndim == 2 and src.shape[1] == 3
    n = src.shape[0]
    if n < 3:
        return 1.0, np.eye(3), np.zeros(3)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    var_s = float(np.sum(X * X) / n)
    cov = (Y.T @ X) / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1.0
    R = U @ np.diag(d) @ Vt
    scale = float(np.sum(S * d) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def write_sparse_pc_ply(rec: Any, out_path: Path) -> int:
    """Write COLMAP points3D as an ASCII PLY for Nerfstudio splatfacto init."""
    pts = []
    colors = []
    for pid in rec.point3D_ids():
        p = rec.points3D[pid]
        xyz = np.asarray(p.xyz, dtype=np.float64)
        rgb = np.asarray(p.color, dtype=np.uint8)
        pts.append(xyz)
        colors.append(rgb)
    if not pts:
        return 0
    pts_a = np.stack(pts, axis=0)
    col_a = np.stack(colors, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts_a)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts_a, col_a):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
    return len(pts_a)


def compute_pose_qc(
    exported_frames: List[Dict[str, Any]],
    wriva_by_name: Dict[str, Dict[str, Any]],
    train_f: List[str],
    val_f: List[str],
    test_f: List[str],
    dropped: Dict[str, List[str]],
    n_points: int,
) -> Dict[str, Any]:
    """Registration counts + median translation error vs WRIVA after Procrustes."""
    exported_names = {Path(f["file_path"]).name for f in exported_frames}
    by_name = {Path(f["file_path"]).name: f for f in exported_frames}

    def count_split(filenames: List[str]) -> int:
        return sum(1 for fn in filenames if Path(fn).name in exported_names or _stem(fn) in {_stem(n) for n in exported_names})

    paired_src = []
    paired_dst = []
    paired_names = []
    for name, fr in by_name.items():
        wr = wriva_by_name.get(name)
        if wr is None or "transform_matrix" not in wr:
            continue
        paired_src.append(_camera_center(_frame_c2w(fr)))
        paired_dst.append(_camera_center(_frame_c2w(wr)))
        paired_names.append(name)

    qc: Dict[str, Any] = {
        "n_exported": len(exported_frames),
        "n_points3d": n_points,
        "train_registered": count_split(train_f),
        "val_registered": count_split(val_f),
        "test_registered": count_split(test_f),
        "train_expected": len(train_f),
        "val_expected": len(val_f),
        "test_expected": len(test_f),
        "dropped": dropped,
        "n_paired_vs_wriva": len(paired_names),
        "pass": False,
        "fail_reasons": [],
    }

    if len(paired_names) >= 3:
        src = np.stack(paired_src, axis=0)
        dst = np.stack(paired_dst, axis=0)
        scale, R, t = procrustes_align(src, dst)
        aligned = (scale * (R @ src.T)).T + t
        errs = np.linalg.norm(aligned - dst, axis=1)
        qc["procrustes"] = {
            "scale": float(scale),
            "median_translation_error_m": float(np.median(errs)),
            "mean_translation_error_m": float(np.mean(errs)),
            "p90_translation_error_m": float(np.percentile(errs, 90)),
            "max_translation_error_m": float(np.max(errs)),
        }
        # Per-image errors for debugging bad holdouts.
        per = sorted(
            (
                {"name": n, "translation_error_m": float(e)}
                for n, e in zip(paired_names, errs)
            ),
            key=lambda d: d["translation_error_m"],
            reverse=True,
        )
        qc["worst_pose_errors"] = per[:15]
    else:
        qc["procrustes"] = None
        qc["fail_reasons"].append("too_few_paired_poses_for_procrustes")

    # QC gates from overnight plan.
    if qc["train_registered"] < qc["train_expected"]:
        qc["fail_reasons"].append(
            f"train_registered {qc['train_registered']} < expected {qc['train_expected']}"
        )
    if qc["test_expected"] > 0 and qc["test_registered"] < max(1, qc["test_expected"] - 1):
        qc["fail_reasons"].append(
            f"test_registered {qc['test_registered']} < min {max(1, qc['test_expected'] - 1)}"
        )
    med = (qc.get("procrustes") or {}).get("median_translation_error_m")
    if med is not None and med > 0.5:
        qc["fail_reasons"].append(f"median_translation_error_m {med:.3f} > 0.5")

    qc["pass"] = len(qc["fail_reasons"]) == 0
    return qc


def export_transforms(
    pack_dir: Path,
    sparse_dir: Path,
    out_dir: Path,
    *,
    symlink_images: bool = True,
) -> Dict[str, Any]:
    pack_dir = pack_dir.resolve()
    sparse_dir = sparse_dir.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    wriva = json.loads((pack_dir / "transforms.json").read_text(encoding="utf-8"))
    train_f, val_f, test_f = load_split_filenames(pack_dir)
    wriva_by_name = {Path(fr["file_path"]).name: fr for fr in wriva.get("frames", [])}

    rec = pycolmap.Reconstruction(str(sparse_dir))
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    frames: List[Dict[str, Any]] = []
    missing: List[str] = []

    for image in rec.images.values():
        name = image.name
        wriva_fr = wriva_by_name.get(name)
        if wriva_fr is None:
            missing.append(name)
            continue

        cam = rec.cameras[image.camera_id]
        K = cam.calibration_matrix()
        w2c_34 = image.cam_from_world.matrix()
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :4] = w2c_34
        c2w = _w2c_to_nerfstudio_c2w(w2c)

        src = pack_dir / "images" / name
        dst = img_out / name
        if symlink_images:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src.resolve())
        elif not dst.is_file():
            shutil.copy2(src, dst)

        frames.append(
            {
                "file_path": f"images/{name}",
                "transform_matrix": c2w.tolist(),
                "fl_x": float(K[0, 0]),
                "fl_y": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
                "w": int(cam.width),
                "h": int(cam.height),
            }
        )

    if missing:
        print(f"Warning: {len(missing)} COLMAP images not in WRIVA pack (skipped): {missing[:5]}")

    exported_names = {Path(f["file_path"]).name for f in frames}
    train_f, val_f, test_f, dropped = _filter_split_lists(train_f, val_f, test_f, exported_names)
    for split, names in dropped.items():
        if names:
            print(f"Warning: {len(names)} {split} filenames dropped (no COLMAP pose): {names}")

    n_points = write_sparse_pc_ply(rec, out_dir / "sparse_pc.ply")
    print(f"Wrote sparse_pc.ply with {n_points} points")

    meta: Dict[str, Any] = {
        k: wriva[k]
        for k in ("wriva_scene", "camera_model")
        if k in wriva
    }
    meta["frames"] = sorted(frames, key=lambda f: f["file_path"])
    meta["train_filenames"] = train_f
    meta["val_filenames"] = val_f
    meta["test_filenames"] = test_f
    meta["colmap_dropped_filenames"] = dropped
    meta["pose_source"] = "colmap_train_only_register"
    meta["source_pack"] = str(pack_dir)
    meta["source_sparse"] = str(sparse_dir)
    if n_points > 0:
        meta["ply_file_path"] = "sparse_pc.ply"

    (out_dir / "transforms.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'transforms.json'} with {len(frames)} frames")

    qc = compute_pose_qc(frames, wriva_by_name, train_f, val_f, test_f, dropped, n_points)
    qc_path = out_dir / "colmap_pose_qc.json"
    qc_path.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {qc_path} pass={qc['pass']} reasons={qc['fail_reasons']}")
    return qc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--copy-images", action="store_true", help="Copy instead of symlink images/")
    ap.add_argument(
        "--require-qc-pass",
        action="store_true",
        help="Exit non-zero if colmap_pose_qc.json fails overnight gates",
    )
    args = ap.parse_args()

    qc = export_transforms(
        args.pack,
        args.sparse,
        args.output,
        symlink_images=not args.copy_images,
    )
    if args.require_qc_pass and not qc.get("pass"):
        raise SystemExit(f"COLMAP QC failed: {qc.get('fail_reasons')}")


if __name__ == "__main__":
    main()
