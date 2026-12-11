#!/usr/bin/env python3
"""
Train-only COLMAP SfM + register val/test cameras (no test triangulation into init cloud).

Reads split lists from ``split_manifest_v2.json`` or ``transforms.json`` filename lists
on a locked WRIVA pack.  Produces ``<output>/sparse/0/`` suitable for Nerfstudio
export via ``colmap_sparse_to_transforms.py``.

After holdout registration, runs global bundle adjustment to refine poses.

Usage:
  python run_colmap_train_only_register.py \\
    --pack /scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100 \\
    --output /scratch/$USER/wriva/.../colmap_sfm_locked

  # Fresh remap (default while debugging overnight):
  python run_colmap_train_only_register.py --pack ... --output ... --force-fresh

  # Resume holdout only (reuse sparse):
  python run_colmap_train_only_register.py --pack ... --output ... --skip-train-if-sparse
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pycolmap


def _stem_from_path(path: str) -> str:
    return Path(path).stem


def load_split_lists(pack_dir: Path) -> Tuple[List[str], List[str], List[str]]:
    """Return train, val, test image basenames (e.g. image_000001.png)."""
    manifest = pack_dir / "split_manifest_v2.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        train, val, test = [], [], []
        for fr in data.get("frames", []):
            name = Path(str(fr["file_path"])).name
            split = fr["split"]
            if split == "train":
                train.append(name)
            elif split == "val":
                val.append(name)
            elif split == "test":
                test.append(name)
        if train and test:
            return sorted(train), sorted(val), sorted(test)

    merged = json.loads((pack_dir / "transforms.json").read_text(encoding="utf-8"))

    def names(key: str) -> List[str]:
        return sorted(Path(p).name for p in merged.get(key, []))

    train = names("train_filenames")
    val = names("val_filenames")
    test = names("test_filenames")
    if not train:
        raise SystemExit(f"No train list in {manifest} or transforms.json")
    return train, val, test


def _symlink_images(src_dir: Path, names: List[str], dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = src_dir / name
        if not src.is_file():
            raise FileNotFoundError(src)
        link = dst_dir / name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(src.resolve())


def _image_count(image_dir: Path) -> int:
    return len([p for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])


def run_train_only_sfm(
    train_dir: Path,
    output_dir: Path,
    *,
    max_num_features: int = 8192,
    num_threads: int = 4,
    max_image_size: int = 1600,
) -> Tuple[Path, Path, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "database.db"
    sfm_path = output_dir / "sparse"

    if database_path.exists():
        database_path.unlink()
    if sfm_path.exists():
        shutil.rmtree(sfm_path)
    sfm_path.mkdir()

    n_train = _image_count(train_dir)
    print(f"Train-only SfM: {n_train} images, max_size={max_image_size}")
    t0 = time.time()
    pycolmap.extract_features(
        database_path,
        train_dir,
        sift_options={
            "max_num_features": max_num_features,
            "max_image_size": max_image_size,
            "num_threads": num_threads,
            "first_octave": -1,
        },
    )
    pycolmap.match_exhaustive(database_path, sift_options={"num_threads": num_threads})
    recs = pycolmap.incremental_mapping(database_path, train_dir, sfm_path)
    if not recs:
        raise RuntimeError("COLMAP train-only reconstruction failed")

    best_idx = max(recs, key=lambda k: recs[k].num_reg_images())
    best_rec = recs[best_idx]
    best_dir = sfm_path / "0"
    if not best_dir.exists():
        alt = sfm_path / str(best_idx)
        if alt.exists():
            alt.rename(best_dir)
    best_rec.write(str(best_dir))

    n_reg = best_rec.num_reg_images()
    print(f"Train SfM done in {time.time() - t0:.1f}s — rec #{best_idx}: {best_rec.summary()}")
    print(f"Train registered {n_reg}/{n_train}")
    if n_reg < n_train:
        print(f"Warning: only {n_reg}/{n_train} train images registered")
    return database_path, best_dir, best_rec


def _holdout_stems(holdout_names: List[str]) -> Set[str]:
    return {_stem_from_path(n) for n in holdout_names}


def _is_holdout_image(name: str, holdout_names: List[str]) -> bool:
    return name in holdout_names or _stem_from_path(name) in _holdout_stems(holdout_names)


def _run_bundle_adjustment(rec: Any, sparse_dir: Path) -> bool:
    """Global BA after holdout registration. Returns True if BA ran."""
    try:
        ba_opts = pycolmap.BundleAdjustmentOptions()
        # Refine extrinsics for all; keep intrinsics more conservative.
        if hasattr(ba_opts, "refine_focal_length"):
            ba_opts.refine_focal_length = True
        if hasattr(ba_opts, "refine_extra_params"):
            ba_opts.refine_extra_params = False
        summary = pycolmap.bundle_adjustment(rec, ba_opts)
        print(f"Bundle adjustment done: {summary}")
        rec.write(str(sparse_dir))
        return True
    except Exception as exc:  # noqa: BLE001 — API differs across pycolmap builds
        print(f"Warning: bundle_adjustment failed ({exc}); trying IncrementalMapper.adjust_global_bundle")
    try:
        db_path = sparse_dir.parent.parent / "database.db"
        if not db_path.is_file():
            print("Warning: no database.db for IncrementalMapper BA fallback")
            return False
        db = pycolmap.Database(str(db_path))
        cache = pycolmap.DatabaseCache.create(db, 15, False, set())
        mapper = pycolmap.IncrementalMapper(cache)
        mapper.begin_reconstruction(rec)
        opts = pycolmap.IncrementalMapperOptions()
        ba_opts = pycolmap.BundleAdjustmentOptions()
        mapper.adjust_global_bundle(opts, ba_opts)
        mapper.end_reconstruction(discard=False)
        rec.write(str(sparse_dir))
        print("IncrementalMapper.adjust_global_bundle done")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: BA fallback also failed: {exc}")
        return False


def register_holdout_images(
    database_path: Path,
    sparse_dir: Path,
    all_images_dir: Path,
    holdout_names: List[str],
    *,
    max_num_features: int = 8192,
    num_threads: int = 4,
    max_image_size: int = 1600,
    run_ba: bool = True,
) -> Dict[str, Any]:
    """Extract features for val/test and register into existing reconstruction."""
    result: Dict[str, Any] = {
        "registered_holdout": [],
        "failed_holdout": [],
        "ba_ran": False,
    }
    if not holdout_names:
        return result

    holdout_dir = all_images_dir.parent / "_colmap_holdout_symlinks"
    _symlink_images(all_images_dir, holdout_names, holdout_dir)

    print(f"Extracting features for {len(holdout_names)} holdout images ...")
    pycolmap.extract_features(
        database_path,
        holdout_dir,
        sift_options={
            "max_num_features": max_num_features,
            "max_image_size": max_image_size,
            "num_threads": num_threads,
            "first_octave": -1,
        },
    )
    pycolmap.match_exhaustive(database_path, sift_options={"num_threads": num_threads})

    rec = pycolmap.Reconstruction(str(sparse_dir))
    n_before = rec.num_reg_images()
    registered_names = {rec.images[i].name for i in rec.reg_image_ids()}

    db = pycolmap.Database(str(database_path))
    cache = pycolmap.DatabaseCache.create(db, 15, False, set())
    mapper = pycolmap.IncrementalMapper(cache)
    mapper.begin_reconstruction(rec)
    opts = pycolmap.IncrementalMapperOptions()
    opts.fix_existing_images = True
    # Allow mild pose refinement during registration.
    opts.abs_pose_refine_focal_length = True
    opts.abs_pose_refine_extra_params = False

    registered_holdout = 0
    failed_holdout: List[str] = []
    for img in cache.images.values():
        if not _is_holdout_image(img.name, holdout_names):
            continue
        if img.name in registered_names:
            continue
        if mapper.register_next_image(opts, img.image_id):
            registered_holdout += 1
            result["registered_holdout"].append(img.name)
            print(f"  registered holdout {img.name}")
        else:
            failed_holdout.append(img.name)
            print(f"  FAILED holdout {img.name}")

    mapper.end_reconstruction(discard=False)
    rec.write(str(sparse_dir))
    print(
        f"Registered {registered_holdout} holdout cameras "
        f"({rec.num_reg_images() - n_before} net new, {rec.num_reg_images()} total)"
    )
    if failed_holdout:
        print(f"Warning: {len(failed_holdout)} holdout images failed registration: {failed_holdout}")
    result["failed_holdout"] = failed_holdout

    if run_ba and (registered_holdout > 0 or True):
        # Always BA once after holdout attempt to refine newly/previously registered poses.
        rec = pycolmap.Reconstruction(str(sparse_dir))
        result["ba_ran"] = _run_bundle_adjustment(rec, sparse_dir)

    return result


def write_run_log(output_dir: Path, log: Dict) -> None:
    (output_dir / "colmap_train_only_log.json").write_text(
        json.dumps(log, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True, help="Locked pack with images/ and split manifest")
    ap.add_argument("--output", type=Path, required=True, help="COLMAP output root (database + sparse/0)")
    ap.add_argument("--max-num-features", type=int, default=8192)
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--max-image-size", type=int, default=1600)
    ap.add_argument("--skip-register", action="store_true", help="Train-only SfM only (debug)")
    ap.add_argument("--no-ba", action="store_true", help="Skip bundle adjustment after holdout registration")
    ap.add_argument(
        "--skip-train-if-sparse",
        action="store_true",
        help="Reuse existing database.db + sparse/0 (resume holdout registration)",
    )
    ap.add_argument(
        "--force-fresh",
        action="store_true",
        help="Ignore existing sparse and remake train SfM from scratch (default for overnight debug)",
    )
    ap.add_argument(
        "--include-eval-in-sfm",
        action="store_true",
        help="Include val+test images in SfM mapping (train-includes-test / leak experiment)",
    )
    args = ap.parse_args()

    pack = args.pack.resolve()
    images_dir = pack / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)

    train_names, val_names, test_names = load_split_lists(pack)
    holdout = val_names + test_names
    if args.include_eval_in_sfm:
        # Intentional leak: map on all available images; still register any leftovers.
        map_names = sorted(set(train_names + val_names + test_names))
        holdout = []
        print(f"--include-eval-in-sfm: mapping on {len(map_names)} images (train+val+test)")
    else:
        map_names = train_names

    args.output.mkdir(parents=True, exist_ok=True)
    database_path = args.output / "database.db"
    sparse_dir = args.output / "sparse" / "0"
    sparse_ready = (
        database_path.is_file()
        and (sparse_dir / "cameras.bin").is_file()
        and (sparse_dir / "images.bin").is_file()
    )

    reuse = args.skip_train_if_sparse and sparse_ready and not args.force_fresh
    train_summary: Optional[str] = None
    n_train_reg: Optional[int] = None

    if reuse:
        print(f"Reusing existing train SfM at {sparse_dir}")
        rec = pycolmap.Reconstruction(str(sparse_dir))
        n_train_reg = rec.num_reg_images()
        train_summary = rec.summary()
    else:
        if args.force_fresh and sparse_ready:
            print("--force-fresh: wiping existing database + sparse")
        train_symlink_dir = args.output / "_train_symlinks"
        if train_symlink_dir.exists():
            shutil.rmtree(train_symlink_dir)
        _symlink_images(images_dir, map_names, train_symlink_dir)
        database_path, sparse_dir, best_rec = run_train_only_sfm(
            train_symlink_dir,
            args.output,
            max_num_features=args.max_num_features,
            num_threads=args.num_threads,
            max_image_size=args.max_image_size,
        )
        n_train_reg = best_rec.num_reg_images()
        train_summary = best_rec.summary()

    holdout_result: Dict[str, Any] = {}
    if not args.skip_register and holdout:
        holdout_result = register_holdout_images(
            database_path,
            sparse_dir,
            images_dir,
            holdout,
            max_num_features=args.max_num_features,
            num_threads=args.num_threads,
            max_image_size=args.max_image_size,
            run_ba=not args.no_ba,
        )
    elif not args.no_ba and not holdout:
        # Still BA after full-include mapping.
        rec = pycolmap.Reconstruction(str(sparse_dir))
        holdout_result = {"ba_ran": _run_bundle_adjustment(rec, sparse_dir)}

    final_rec = pycolmap.Reconstruction(str(sparse_dir))
    reg_names = sorted({final_rec.images[i].name for i in final_rec.reg_image_ids()})
    log = {
        "pycolmap_version": getattr(pycolmap, "__version__", "unknown"),
        "pack": str(pack),
        "output": str(args.output.resolve()),
        "train_count": len(train_names),
        "val_count": len(val_names),
        "test_count": len(test_names),
        "map_count": len(map_names),
        "train_registered": n_train_reg,
        "final_registered": final_rec.num_reg_images(),
        "registered_names": reg_names,
        "sparse_dir": str(sparse_dir),
        "force_fresh": bool(args.force_fresh),
        "include_eval_in_sfm": bool(args.include_eval_in_sfm),
        "train_summary": train_summary,
        "holdout": holdout_result,
        "qc_hints": {
            "expect_train_registered": len(map_names) if args.include_eval_in_sfm else len(train_names),
            "expect_test_min": max(0, len(test_names) - 1),
        },
    }
    write_run_log(args.output, log)
    print(f"Wrote {sparse_dir}")
    print(f"Log: {args.output / 'colmap_train_only_log.json'}")
    print(f"Final registered: {final_rec.num_reg_images()}")


if __name__ == "__main__":
    main()
