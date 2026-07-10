#!/usr/bin/env python3
"""
Train-only COLMAP SfM + register val/test cameras (no test triangulation into init cloud).

Reads split lists from ``split_manifest_v2.json`` or ``transforms.json`` filename lists
on a locked WRIVA pack.  Produces ``<output>/sparse/0/`` suitable for Nerfstudio
export via ``colmap_sparse_to_transforms.py``.

Usage:
  python run_colmap_train_only_register.py \\
    --pack /scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100 \\
    --output /scratch/$USER/wriva/.../colmap_sfm_locked
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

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
    max_image_size: int = 1200,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "database.db"
    sfm_path = output_dir / "sparse"

    if database_path.exists():
        database_path.unlink()
    if sfm_path.exists():
        shutil.rmtree(sfm_path)
    sfm_path.mkdir()

    print(f"Train-only SfM: {_image_count(train_dir)} images, max_size={max_image_size}")
    t0 = time.time()
    pycolmap.extract_features(
        database_path,
        train_dir,
        sift_options={
            "max_num_features": max_num_features,
            "max_image_size": max_image_size,
            "num_threads": num_threads,
            "first_octave": 0,
        },
    )
    pycolmap.match_exhaustive(database_path, sift_options={"num_threads": num_threads})
    recs = pycolmap.incremental_mapping(database_path, train_dir, sfm_path)
    if not recs:
        raise RuntimeError("COLMAP train-only reconstruction failed")

    best_idx = max(recs, key=lambda k: recs[k].num_reg_images())
    best_dir = sfm_path / "0"
    if not best_dir.exists():
        alt = sfm_path / str(best_idx)
        if alt.exists():
            alt.rename(best_dir)

    print(f"Train SfM done in {time.time() - t0:.1f}s — rec #{best_idx}: {recs[best_idx].summary()}")
    return database_path, best_dir


def _holdout_stems(holdout_names: List[str]) -> Set[str]:
    return {_stem_from_path(n) for n in holdout_names}


def _is_holdout_image(name: str, holdout_names: List[str]) -> bool:
    return name in holdout_names or _stem_from_path(name) in _holdout_stems(holdout_names)


def register_holdout_images(
    database_path: Path,
    sparse_dir: Path,
    all_images_dir: Path,
    holdout_names: List[str],
    *,
    max_num_features: int = 8192,
    num_threads: int = 4,
    max_image_size: int = 1200,
) -> None:
    """Extract features for val/test and register into existing reconstruction."""
    if not holdout_names:
        return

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
            "first_octave": 0,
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
    opts.abs_pose_refine_focal_length = False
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
    ap.add_argument("--max-image-size", type=int, default=1200)
    ap.add_argument("--skip-register", action="store_true", help="Train-only SfM only (debug)")
    ap.add_argument(
        "--skip-train-if-sparse",
        action="store_true",
        help="Reuse existing database.db + sparse/0 (resume holdout registration)",
    )
    args = ap.parse_args()

    pack = args.pack.resolve()
    images_dir = pack / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)

    train_names, val_names, test_names = load_split_lists(pack)
    holdout = val_names + test_names

    database_path = args.output / "database.db"
    sparse_dir = args.output / "sparse" / "0"
    sparse_ready = (
        database_path.is_file()
        and (sparse_dir / "cameras.bin").is_file()
        and (sparse_dir / "images.bin").is_file()
    )

    if args.skip_train_if_sparse and sparse_ready:
        print(f"Reusing existing train SfM at {sparse_dir}")
    else:
        train_symlink_dir = args.output / "_train_symlinks"
        _symlink_images(images_dir, train_names, train_symlink_dir)
        database_path, sparse_dir = run_train_only_sfm(
            train_symlink_dir,
            args.output,
            max_num_features=args.max_num_features,
            num_threads=args.num_threads,
            max_image_size=args.max_image_size,
        )

    if not args.skip_register and holdout:
        register_holdout_images(
            database_path,
            sparse_dir,
            images_dir,
            holdout,
            max_num_features=args.max_num_features,
            num_threads=args.num_threads,
            max_image_size=args.max_image_size,
        )

    log = {
        "pycolmap_version": getattr(pycolmap, "__version__", "unknown"),
        "pack": str(pack),
        "output": str(args.output.resolve()),
        "train_count": len(train_names),
        "val_count": len(val_names),
        "test_count": len(test_names),
        "sparse_dir": str(sparse_dir),
    }
    write_run_log(args.output, log)
    print(f"Wrote {sparse_dir}")
    print(f"Log: {args.output / 'colmap_train_only_log.json'}")


if __name__ == "__main__":
    main()
