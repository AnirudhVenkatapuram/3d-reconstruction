#!/usr/bin/env python3
"""Rebuild the canonical PNG grid from a released Princeton365 NVS sequence."""
import argparse
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pycolmap

from run import MANIFEST, camera_pack, verify_images


def sampling_grid(camera):
    calibration = camera.calibration_matrix()
    scale = min(1, 1008 / max(camera.width, camera.height))
    width, height = round(camera.width * scale), round(camera.height * scale)
    xscale, yscale = width / camera.width, height / camera.height
    fx, fy = calibration[0, 0] * xscale, calibration[1, 1] * yscale
    cx, cy = calibration[0, 2] * xscale, calibration[1, 2] * yscale
    u, v = np.meshgrid(np.arange(width) + .5, np.arange(height) + .5)
    rays = np.stack(((u - cx) / fx, (v - cy) / fy), axis=-1).reshape(-1, 2)
    grid = camera.img_from_cam(rays).reshape(height, width, 2).astype(np.float32) - .5
    return grid, (width, height, fx, fy, cx, cy)


def prepare(capture, sequence, output):
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    _, transforms = camera_pack(capture, "C")
    reference = pycolmap.Reconstruction(str(sequence / "our_gt_to_user"))
    images = sequence / "images_stride_10"
    by_name = {Path(image.name).stem: image for image in reference.images.values()
               if (images / Path(image.name).name).is_file()}
    cv2.setNumThreads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paper1-princeton-", dir=output.parent) as directory:
        staging = Path(directory) / "images"
        staging.mkdir()
        grids = {}
        for frame in transforms["frames"]:
            target = Path(frame["file_path"])
            image = by_name.get(target.stem)
            if image is None:
                raise ValueError(f"Released data has no reference image for {target.stem}")
            camera = reference.cameras[image.camera_id]
            if image.camera_id not in grids:
                grids[image.camera_id] = sampling_grid(camera)
            pixels, intrinsics = grids[image.camera_id]
            expected = [frame[k] for k in ("w", "h", "fl_x", "fl_y", "cx", "cy")]
            if not np.allclose(intrinsics, expected, atol=1e-8, rtol=0):
                raise ValueError(f"Camera intrinsics differ from the frozen grid for {target.stem}")
            source = images / Path(image.name).name
            rgb = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if rgb is None or rgb.shape[:2] != (camera.height, camera.width):
                raise ValueError(f"Released image grid differs from its camera: {source}")
            remapped = cv2.remap(rgb, pixels, None, cv2.INTER_LINEAR)
            if not cv2.imwrite(str(staging / target.name), remapped):
                raise ValueError(f"Could not write {target.name}")
        verify_images(capture, transforms, staging)
        staging.rename(output)
    print(f"Recreated and verified {len(transforms['frames'])} canonical PNGs at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", choices=[key for key in MANIFEST["captures"] if key.startswith("princeton365-")], required=True)
    parser.add_argument("--sequence", type=Path, required=True, help="Extracted NVS/new_scanning_<id> directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for canonical PNGs")
    args = parser.parse_args()
    try:
        prepare(MANIFEST["captures"][args.capture], args.sequence, args.output)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
