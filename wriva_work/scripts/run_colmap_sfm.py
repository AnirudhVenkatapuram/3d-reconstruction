#!/usr/bin/env python3
"""
Run COLMAP Structure-from-Motion on a directory of images using pycolmap.

Produces a COLMAP sparse reconstruction (cameras.bin, images.bin, points3D.bin)
that can be fed directly into nerfstudio's splatfacto via the colmap dataparser.

Usage:
    python run_colmap_sfm.py --images /path/to/images --output /path/to/colmap_sfm
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pycolmap


def run_sfm(
    image_dir: Path,
    output_dir: Path,
    *,
    max_num_features: int = 8192,
    num_threads: int = 4,
    max_image_size: int = 1600,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "database.db"
    sfm_path = output_dir / "sparse"

    if database_path.exists():
        database_path.unlink()
    if sfm_path.exists():
        shutil.rmtree(sfm_path)
    sfm_path.mkdir()

    image_dir = image_dir.resolve()
    num_images = len([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ])
    print(f"Found {num_images} images in {image_dir}")
    print(f"Settings: max_image_size={max_image_size}, num_threads={num_threads}, "
          f"max_num_features={max_num_features}")

    t0 = time.time()
    print("Step 1/3: Extracting SIFT features...")
    pycolmap.extract_features(
        database_path,
        image_dir,
        sift_options={
            "max_num_features": max_num_features,
            "max_image_size": max_image_size,
            "num_threads": num_threads,
            "first_octave": 0,
        },
    )
    t1 = time.time()
    print(f"  Feature extraction: {t1 - t0:.1f}s")

    print("Step 2/3: Exhaustive matching...")
    pycolmap.match_exhaustive(
        database_path,
        sift_options={"num_threads": num_threads},
    )
    t2 = time.time()
    print(f"  Matching: {t2 - t1:.1f}s")

    print("Step 3/3: Incremental mapping (sparse reconstruction)...")
    recs = pycolmap.incremental_mapping(
        database_path,
        image_dir,
        sfm_path,
    )
    t3 = time.time()
    print(f"  Reconstruction: {t3 - t2:.1f}s")
    print(f"  Total SfM time: {t3 - t0:.1f}s")

    if not recs:
        raise RuntimeError("COLMAP reconstruction failed -- no models produced")

    for idx, rec in recs.items():
        print(f"  Reconstruction #{idx}: {rec.summary()}")

    best_idx = max(recs, key=lambda k: recs[k].num_reg_images())
    best = recs[best_idx]
    best_dir = sfm_path / "0"
    if not best_dir.exists():
        actual_dir = sfm_path / str(best_idx)
        if actual_dir.exists():
            actual_dir.rename(best_dir)

    print(f"\nBest reconstruction: #{best_idx}")
    print(f"  Registered images: {best.num_reg_images()} / {num_images}")
    print(f"  3D points: {best.num_points3D()}")
    print(f"  Output: {best_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True,
                    help="Directory of input images")
    ap.add_argument("--output", type=Path, required=True,
                    help="Output directory for COLMAP reconstruction")
    ap.add_argument("--max-num-features", type=int, default=8192,
                    help="Max SIFT features per image (default: 8192)")
    ap.add_argument("--num-threads", type=int, default=4,
                    help="CPU threads for extraction/matching (default: 4)")
    ap.add_argument("--max-image-size", type=int, default=1600,
                    help="Downscale images so max dim <= this before SIFT (default: 1600)")
    args = ap.parse_args()

    if not args.images.is_dir():
        raise FileNotFoundError(f"Images directory not found: {args.images}")

    run_sfm(
        args.images,
        args.output,
        max_num_features=args.max_num_features,
        num_threads=args.num_threads,
        max_image_size=args.max_image_size,
    )


if __name__ == "__main__":
    main()
