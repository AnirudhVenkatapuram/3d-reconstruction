"""Tiny pack loader for the standalone FSGR trainer.

Reads a Nerfstudio ``transforms.json`` (Blender-style: ``camera_angle_x``,
``frames`` with ``transform_matrix`` + ``file_path``) and emits per-frame
``StandaloneFrame`` records.  Pure ``torch`` so the standalone smoke test can
run on CPU without nerfstudio.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch


@dataclass
class StandaloneFrame:
    stem: str
    image_path: Path
    image_hw: torch.Tensor  # (H, W, 3) float in [0, 1]
    intrinsics_K: torch.Tensor  # (3, 3)
    c2w: torch.Tensor  # (4, 4)


def _load_image(path: Path) -> torch.Tensor:
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


def _intrinsics_from_transforms(data: dict, h: int, w: int) -> torch.Tensor:
    """Construct ``(3, 3)`` K from a transforms.json dict."""
    fx = data.get("fl_x")
    fy = data.get("fl_y")
    if fx is None and "camera_angle_x" in data:
        fx = 0.5 * w / math.tan(0.5 * float(data["camera_angle_x"]))
    if fy is None and "camera_angle_y" in data:
        fy = 0.5 * h / math.tan(0.5 * float(data["camera_angle_y"]))
    if fy is None and fx is not None:
        fy = fx
    cx = float(data.get("cx", 0.5 * w))
    cy = float(data.get("cy", 0.5 * h))
    K = torch.tensor(
        [[float(fx or 1.0), 0.0, cx], [0.0, float(fy or 1.0), cy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    return K


def load_pack(
    pack_root: Path | str,
    *,
    images_subdir: Optional[str] = None,
    split: str = "all",
    max_frames: int = 0,
) -> List[StandaloneFrame]:
    """Read every frame of a pack into memory.

    Args:
        pack_root: directory containing ``transforms.json`` and ``images/``.
        images_subdir: override the relative path resolution (e.g. ``images_4``).
        split: ``"all"``, ``"train"``, or ``"test"`` -- uses
               ``train_filenames`` / ``test_filenames`` lists if present.
        max_frames: cap on returned frames (0 = no cap).
    """
    root = Path(pack_root)
    transforms = root / "transforms.json"
    if not transforms.is_file():
        raise FileNotFoundError(transforms)
    with transforms.open() as f:
        data = json.load(f)

    frames = data.get("frames", [])
    split_filenames: Optional[set] = None
    if split == "train" and "train_filenames" in data:
        split_filenames = {Path(p).stem for p in data["train_filenames"]}
    elif split == "test" and "test_filenames" in data:
        split_filenames = {Path(p).stem for p in data["test_filenames"]}

    out: List[StandaloneFrame] = []
    for frame in frames:
        rel = frame["file_path"]
        if images_subdir is not None:
            rel = str(Path(images_subdir) / Path(rel).name)
        path = (root / rel).resolve()
        if not path.is_file():
            # transforms file_paths can be missing extensions
            for ext in (".png", ".jpg", ".jpeg"):
                if path.with_suffix(ext).is_file():
                    path = path.with_suffix(ext)
                    break
        stem = path.stem
        if split_filenames is not None and stem not in split_filenames:
            continue
        if not path.is_file():
            continue
        img = _load_image(path)
        h, w = img.shape[:2]
        K = _intrinsics_from_transforms(data, h, w)
        c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
        out.append(StandaloneFrame(stem=stem, image_path=path, image_hw=img, intrinsics_K=K, c2w=c2w))
        if max_frames and len(out) >= max_frames:
            break
    return out


def init_random_gaussians(
    n: int,
    *,
    extent: float = 1.0,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> dict:
    """Random initial Gaussian state for the standalone trainer."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    means = (torch.rand(n, 3, generator=g) - 0.5) * 2.0 * extent
    scales = torch.full((n, 3), -2.0)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    opacities = torch.full((n, 1), 0.0)
    features_dc = torch.rand(n, 3, generator=g) - 0.5
    out = {
        "means": means.to(dtype),
        "scales": scales.to(dtype),
        "quats": quats.to(dtype),
        "opacities": opacities.to(dtype),
        "features_dc": features_dc.to(dtype),
    }
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


__all__ = ["StandaloneFrame", "load_pack", "init_random_gaussians"]
