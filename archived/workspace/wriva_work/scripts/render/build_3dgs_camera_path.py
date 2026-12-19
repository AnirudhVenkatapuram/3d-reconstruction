#!/usr/bin/env python3
"""
Build a camera path JSON for ns-render from a trained splatfacto/colmap model.

Preferred: pass --poses-from-config pointing to the same config.yml used for training.
That reloads ColmapDataParser and uses the exact train camera_to_worlds tensors
(including auto_orient, centering, and scale) — no manual COLMAP math.

Legacy: --sparse-dir + --dataparser-transforms (can drift from training; avoid if possible).

Usage:
    python build_3dgs_camera_path.py --poses-from-config /path/to/config.yml -o out.json \\
        --steps 300 --seconds 15 --mode training
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from nerfstudio.configs.method_configs import all_methods
from nerfstudio.data.utils.colmap_parsing_utils import qvec2rotmat, read_images_binary
from nerfstudio.engine.trainer import TrainerConfig


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def _viewmatrix(lookat: np.ndarray, up: np.ndarray, pos: np.ndarray) -> np.ndarray:
    vec2 = _normalize(lookat)
    vec1_avg = _normalize(up)
    vec0 = _normalize(np.cross(vec1_avg, vec2))
    vec1 = _normalize(np.cross(vec2, vec0))
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = vec0
    c2w[:3, 1] = vec1
    c2w[:3, 2] = vec2
    c2w[:3, 3] = pos
    return c2w


def _rotation_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation to quaternion [w, x, y, z]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 0.5 / math.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


def _quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to 3x3 rotation."""
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions."""
    dot = np.dot(q0, q1)
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = min(dot, 1.0)
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)
    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return s0 * q0 + s1 * q1


def _interp_c2w(c2w_a: np.ndarray, c2w_b: np.ndarray, t: float) -> np.ndarray:
    """Interpolate between two 4x4 c2w matrices (SLERP rotation, LERP position)."""
    pos = (1 - t) * c2w_a[:3, 3] + t * c2w_b[:3, 3]
    q0 = _rotation_to_quat(c2w_a[:3, :3])
    q1 = _rotation_to_quat(c2w_b[:3, :3])
    q = _slerp(q0, q1, t)
    R = _quat_to_rotation(q)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R
    c2w[:3, 3] = pos
    return c2w


def colmap_to_nerfstudio_c2w(
    qvec: np.ndarray,
    tvec: np.ndarray,
    *,
    assume_colmap_world_coordinate_convention: bool = True,
) -> np.ndarray:
    """
    Match nerfstudio `ColmapDataParser._get_all_images_and_cameras` exactly:
    OpenCV (COLMAP) camera frame -> OpenGL / nerfstudio, then optional world-axis remap.
    """
    rotation = qvec2rotmat(qvec)
    translation = tvec.reshape(3, 1)
    w2c = np.concatenate([rotation, translation], axis=1)
    w2c = np.concatenate([w2c, np.array([[0.0, 0.0, 0.0, 1.0]])], axis=0)
    c2w = np.linalg.inv(w2c).astype(np.float64)
    # COLMAP (OpenCV) -> nerfstudio (OpenGL): flip camera Y and Z axes
    c2w[0:3, 1:3] *= -1
    if assume_colmap_world_coordinate_convention:
        # Map COLMAP gravity (-Y) to nerfstudio (+Z up) convention
        c2w = c2w[np.array([0, 2, 1, 3]), :]
        c2w[2, :] *= -1
    return c2w


def load_colmap_c2ws_nerfstudio(
    images_bin: Path,
    *,
    assume_colmap_world_coordinate_convention: bool = True,
) -> list[np.ndarray]:
    """Same image order as nerfstudio: sorted by COLMAP image_id."""
    im_id_to_image = read_images_binary(str(images_bin))
    ordered_ids = sorted(im_id_to_image.keys())
    return [
        colmap_to_nerfstudio_c2w(
            im_id_to_image[i].qvec,
            im_id_to_image[i].tvec,
            assume_colmap_world_coordinate_convention=assume_colmap_world_coordinate_convention,
        )
        for i in ordered_ids
    ]


def read_colmap_cameras_bin(path: Path):
    """Read COLMAP cameras.bin -> dict of camera_id -> (model_id, width, height, params)."""
    import struct
    cameras = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id = struct.unpack("<I", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            width = struct.unpack("<Q", f.read(8))[0]
            height = struct.unpack("<Q", f.read(8))[0]
            num_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 4, 5: 5}.get(model_id, 4)
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            cameras[cam_id] = (model_id, width, height, params)
    return cameras


def apply_dataparser_transform(c2ws, transform_3x4, scale):
    """Apply nerfstudio's dataparser transform to camera-to-world matrices."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :] = np.array(transform_3x4, dtype=np.float64)

    transformed = []
    for c2w in c2ws:
        new_c2w = T @ c2w
        new_c2w[:3, 3] *= scale
        transformed.append(new_c2w)
    return transformed


def load_train_poses_from_config(config_path: Path):
    """
    Exact train-split camera_to_worlds from the ColmapDataParser (same as training).
    Returns (list of 4x4 c2w), fy, height, width for the first camera (all share intrinsics).
    """
    config = yaml.load(config_path.read_text(), Loader=yaml.Loader)
    assert isinstance(config, TrainerConfig)
    config.pipeline.datamanager._target = all_methods[config.method_name].pipeline.datamanager._target
    dataparser = config.pipeline.datamanager.dataparser.setup()
    outs = dataparser.get_dataparser_outputs(split="train")
    cam = outs.cameras
    n = cam.camera_to_worlds.shape[0]
    c2ws = []
    for i in range(n):
        c34 = cam.camera_to_worlds[i].detach().cpu().numpy()
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :] = c34
        c2ws.append(c2w)
    fy = float(cam.fy[0].detach().cpu().item())
    H = int(cam.height[0].detach().cpu().item())
    W = int(cam.width[0].detach().cpu().item())
    print(f"  Loaded {len(c2ws)} train cameras from dataparser ({config_path.name})")
    return c2ws, fy, H, W


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--poses-from-config",
        type=Path,
        default=None,
        help="Trained model config.yml — use exact train cameras (recommended)",
    )
    ap.add_argument("--sparse-dir", type=Path, default=None,
                    help="COLMAP sparse dir (legacy; omit if --poses-from-config set)")
    ap.add_argument("--dataparser-transforms", type=Path, default=None,
                    help="dataparser_transforms.json (legacy; omit if --poses-from-config set)")
    ap.add_argument("-o", "--output", type=Path, default=Path("camera_path_3dgs.json"))
    ap.add_argument("--steps", type=int, default=300,
                    help="Number of frames in the flythrough")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--mode", choices=["line", "orbit", "training"], default="line",
                    help="Camera path mode: line between first/last camera, "
                         "orbit around centroid, or interpolate through all training views")
    ap.add_argument("--orbit-radius-factor", type=float, default=1.0,
                    help="Scale factor for orbit radius relative to mean camera distance")
    ap.add_argument("--downscale", type=int, default=1,
                    help="Downscale resolution by this factor")
    ap.add_argument(
        "--assume-colmap-world",
        dest="assume_colmap_world",
        action="store_true",
        default=True,
        help="Apply COLMAP->nerfstudio world remap (default: on; must match colmap dataparser)",
    )
    ap.add_argument(
        "--no-assume-colmap-world",
        dest="assume_colmap_world",
        action="store_false",
        help="Skip world-axis remap (only if training used assume_colmap_world_coordinate_convention=False)",
    )
    args = ap.parse_args()

    use_config_poses = args.poses_from_config is not None
    if use_config_poses:
        c2ws, fy, H0, W0 = load_train_poses_from_config(args.poses_from_config)
    else:
        if args.sparse_dir is None or args.dataparser_transforms is None:
            ap.error("Either pass --poses-from-config, or both --sparse-dir and --dataparser-transforms")
        dp_data = json.loads(args.dataparser_transforms.read_text())
        transform_3x4 = dp_data["transform"]
        scale = dp_data["scale"]

        raw_c2ws = load_colmap_c2ws_nerfstudio(
            args.sparse_dir / "images.bin",
            assume_colmap_world_coordinate_convention=args.assume_colmap_world,
        )
        print(f"  Loaded {len(raw_c2ws)} poses (nerfstudio COLMAP convention, sorted by image_id)")
        cameras = read_colmap_cameras_bin(args.sparse_dir / "cameras.bin")
        cam_info = list(cameras.values())[0]
        orig_W, orig_H = cam_info[1], cam_info[2]
        focal = cam_info[3][0]

        c2ws = apply_dataparser_transform(raw_c2ws, transform_3x4, scale)
        H0 = orig_H // args.downscale
        W0 = orig_W // args.downscale
        fy = focal / args.downscale

    centers = np.array([c[:3, 3] for c in c2ws])
    centroid = centers.mean(axis=0)

    ups = np.array([-c[:3, 1] for c in c2ws])
    world_up = _normalize(ups.mean(axis=0))

    W = args.width or W0
    H = args.height or H0
    fov = float(math.degrees(2.0 * math.atan(H / (2.0 * fy))))
    aspect = W / H

    path_cams = []

    if args.mode == "line":
        p0, p1 = centers[0], centers[-1]
        for k in range(args.steps):
            t = k / max(args.steps - 1, 1)
            pos = (1 - t) * p0 + t * p1
            look = centroid - pos
            c2w = _viewmatrix(look, world_up, pos)
            path_cams.append({
                "camera_to_world": c2w.flatten().tolist(),
                "fov": fov,
                "aspect": aspect,
            })

    elif args.mode == "orbit":
        mean_dist = np.linalg.norm(centers - centroid, axis=1).mean()
        radius = mean_dist * args.orbit_radius_factor
        mean_height = centroid[1]
        for k in range(args.steps):
            angle = 2 * math.pi * k / args.steps
            pos = centroid + np.array([
                radius * math.cos(angle),
                0.0,
                radius * math.sin(angle),
            ])
            look = centroid - pos
            c2w = _viewmatrix(look, world_up, pos)
            path_cams.append({
                "camera_to_world": c2w.flatten().tolist(),
                "fov": fov,
                "aspect": aspect,
            })

    elif args.mode == "training":
        n = len(c2ws)
        for k in range(args.steps):
            t = k / max(args.steps - 1, 1) * (n - 1)
            i0 = int(t)
            i1 = min(i0 + 1, n - 1)
            frac = t - i0

            c2w = _interp_c2w(c2ws[i0], c2ws[i1], frac)
            path_cams.append({
                "camera_to_world": c2w.flatten().tolist(),
                "fov": fov,
                "aspect": aspect,
            })

    blob = {
        "camera_type": "perspective",
        "render_height": H,
        "render_width": W,
        "seconds": args.seconds,
        "camera_path": path_cams,
    }
    args.output.write_text(json.dumps(blob, indent=2) + "\n")
    print(f"Wrote {args.output}: {len(path_cams)} frames, {args.seconds}s, "
          f"{W}x{H}, mode={args.mode}")
    print(f"  Scene centroid: {centroid}")
    print(f"  Camera range: {centers.min(0)} to {centers.max(0)}")


if __name__ == "__main__":
    main()
