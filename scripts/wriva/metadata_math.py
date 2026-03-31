"""
WRIVA TA2 / reference JSON → Nerfstudio-oriented camera geometry.

Verified against scratch exports: OPK (omega, phi, kappa) in degrees uses
R = Rx(ω) @ Ry(φ) @ Rz(κ) for the camera_to_world rotation, and ENU position
from pymap3d.geodetic2enu relative to a reference lat/lon/alt.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymap3d

_FRAME_KEYS = ("omega", "phi", "kappa", "lat", "lon", "alt")


def _Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def opk_deg_to_rotation_cam2world(omega_deg: float, phi_deg: float, kappa_deg: float) -> np.ndarray:
    """Rotation (3x3) mapping camera coordinates to ENU/world (matches WRIVA → Nerfstudio scratch check)."""
    om, ph, kp = map(math.radians, (omega_deg, phi_deg, kappa_deg))
    return _Rx(om) @ _Ry(ph) @ _Rz(kp)


def enu_translation(
    lat: float, lon: float, alt: float, ref_lat: float, ref_lon: float, ref_alt: float
) -> np.ndarray:
    e, n, u = pymap3d.geodetic2enu(lat, lon, alt, ref_lat, ref_lon, ref_alt)
    return np.array([e, n, u], dtype=np.float64)


def pose_enu_to_c2w(
    extrinsics: Dict[str, Any], ref_lat: float, ref_lon: float, ref_alt: float
) -> np.ndarray:
    """4x4 camera-to-world in the same ENU frame as Nerfstudio export."""
    ex = extrinsics
    R = opk_deg_to_rotation_cam2world(float(ex["omega"]), float(ex["phi"]), float(ex["kappa"]))
    t = enu_translation(float(ex["lat"]), float(ex["lon"]), float(ex["alt"]), ref_lat, ref_lon, ref_alt)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def intrinsics_to_nerf_frame(meta: Dict[str, Any], image_basename: str) -> Dict[str, Any]:
    """Build one transforms.json frame dict (OPencv / perspective)."""
    intr = meta["intrinsics"]
    ex = meta["extrinsics"]
    h, w = int(intr["rows"]), int(intr["columns"])

    ref = meta["_wriva_ref_lla"]
    c2w = pose_enu_to_c2w(ex, ref[0], ref[1], ref[2])

    out: Dict[str, Any] = {
        "file_path": f"images/{image_basename}",
        "transform_matrix": c2w.tolist(),
        "camera_model": "OPENCV",
        "fl_x": float(intr["fx"]),
        "fl_y": float(intr["fy"]),
        "cx": float(intr["cx"]),
        "cy": float(intr["cy"]),
        "w": w,
        "h": h,
        "k1": float(intr.get("k1", 0.0)),
        "k2": float(intr.get("k2", 0.0)),
        "p1": float(intr.get("p1", 0.0)),
        "p2": float(intr.get("p2", 0.0)),
    }
    if intr.get("k3") is not None:
        out["k3"] = float(intr["k3"])
    return out


def load_json_metadata_dir(metadata_dir: Path) -> List[Dict[str, Any]]:
    """
    Load all WRIVA-per-frame JSON files sorted by stem (image_000001, …).
    The JSON stem is the canonical key; ``fname`` inside JSON may differ (TA2 uses
    long original filenames while ``input/images`` uses ``image_*.jpg``).
    """
    paths = sorted(metadata_dir.glob("*.json"), key=lambda p: p.stem)
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def pair_metadata_to_input_images(
    metadata_dir: Path, images_dir: Path
) -> List[Tuple[Dict[str, Any], Path]]:
    """
    Pair each metadata JSON with an image path: prefer ``images/{stem}.jpg`` then
    ``images/{stem}.png``, else fall back to resolving ``meta['fname']`` if that file exists.
    """
    rows: List[Tuple[Dict[str, Any], Path]] = []
    for p in sorted(metadata_dir.glob("*.json"), key=lambda x: x.stem):
        meta = json.loads(p.read_text(encoding="utf-8"))
        stem = p.stem
        candidates = [
            images_dir / f"{stem}.jpg",
            images_dir / f"{stem}.jpeg",
            images_dir / f"{stem}.png",
        ]
        chosen: Optional[Path] = None
        for c in candidates:
            if c.is_file():
                chosen = c
                break
        if chosen is None and meta.get("fname"):
            alt = images_dir / Path(meta["fname"]).name
            if alt.is_file():
                chosen = alt
        if chosen is None:
            raise FileNotFoundError(
                f"No image for metadata {p.name}; tried {[c.name for c in candidates]} "
                f"and fname={meta.get('fname')!r}"
            )
        rows.append((meta, chosen))
    return rows
