#!/usr/bin/env python3
"""
Export COLMAP sparse reconstruction + locked split lists to Nerfstudio ``transforms.json``.

Preserves ``train_filenames`` / ``val_filenames`` / ``test_filenames`` from the source
pack, **filtered to images with COLMAP poses**, so Nerfstudio training does not
reference unregistered views.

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


def _w2c_to_nerfstudio_c2w(w2c: np.ndarray) -> List[float]:
    """COLMAP world-to-camera 4x4 -> Nerfstudio camera-to-world (OpenGL convention)."""
    c2w = np.linalg.inv(w2c)
    # Nerfstudio expects OpenGL camera axes; COLMAP uses different convention.
    # Flip Y and Z to match typical nerfstudio-data packs.
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return (c2w @ flip).tolist()


def export_transforms(
    pack_dir: Path,
    sparse_dir: Path,
    out_dir: Path,
    *,
    symlink_images: bool = True,
) -> None:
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
                "transform_matrix": c2w,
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

    (out_dir / "transforms.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'transforms.json'} with {len(frames)} frames")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--copy-images", action="store_true", help="Copy instead of symlink images/")
    args = ap.parse_args()

    export_transforms(
        args.pack,
        args.sparse,
        args.output,
        symlink_images=not args.copy_images,
    )


if __name__ == "__main__":
    main()
