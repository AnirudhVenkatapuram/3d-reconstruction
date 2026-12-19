"""Load WRIVA metadata and attach modality tags to Nerfstudio packs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _stem_from_frame(frame: Dict[str, Any]) -> str:
    return Path(str(frame.get("file_path", ""))).name


def _find_images_dir(scene_root: Path) -> Path:
    for p in (scene_root / "input" / "images", scene_root / "images", scene_root / "inputs" / "images"):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"No images/ under {scene_root}")


def _find_metadata_dir(scene_root: Path) -> Path:
    for p in (
        scene_root / "input" / "metadata",
        scene_root / "reference" / "ta2_metadata",
        scene_root / "reference" / "metadata",
    ):
        if p.is_dir() and any(p.glob("*.json")):
            return p
    raise FileNotFoundError(f"No metadata under {scene_root}")


def load_frame_metadata_from_scene(scene_root: Path) -> Dict[str, Dict[str, Any]]:
    """Map image stem -> metadata fields (type, alt, lat, lon)."""
    scene_root = scene_root.resolve()
    meta_dir = _find_metadata_dir(scene_root)
    out: Dict[str, Dict[str, Any]] = {}
    for mf in sorted(meta_dir.glob("*.json")):
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        fname = m.get("fname") or mf.stem
        stem = Path(str(fname)).stem
        ex = m.get("extrinsics") or {}
        out[stem] = {
            "wriva_type": m.get("type") or "unknown",
            "wriva_alt_m": ex.get("alt"),
            "wriva_lat": ex.get("lat"),
            "wriva_lon": ex.get("lon"),
        }
    return out


def load_frame_metadata_from_pack(pack_root: Path) -> Dict[str, Dict[str, Any]]:
    """Read transforms.json frames; return existing wriva_* fields or empty."""
    pack_root = pack_root.resolve()
    tf = pack_root / "transforms.json"
    if not tf.is_file():
        raise FileNotFoundError(tf)
    data = json.loads(tf.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for fr in data.get("frames") or []:
        stem = _stem_from_frame(fr)
        out[stem] = {
            "wriva_type": fr.get("wriva_type", "unknown"),
            "wriva_alt_m": fr.get("wriva_alt_m"),
            "wriva_lat": fr.get("wriva_lat"),
            "wriva_lon": fr.get("wriva_lon"),
        }
    return out


def enrich_pack_frames(
    pack_root: Path,
    scene_root: Optional[Path] = None,
) -> None:
    """Write wriva_type / wriva_alt_m onto every frame in transforms.json."""
    pack_root = pack_root.resolve()
    tf = pack_root / "transforms.json"
    data = json.loads(tf.read_text(encoding="utf-8"))
    if scene_root is not None:
        meta_by_stem = load_frame_metadata_from_scene(scene_root)
    else:
        meta_by_stem = {}
    for fr in data.get("frames") or []:
        stem = Path(_stem_from_frame(fr)).stem
        if stem in meta_by_stem:
            fr.update(meta_by_stem[stem])
        elif "wriva_type" not in fr:
            fr["wriva_type"] = "unknown"
    tf.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def list_pack_image_stems(pack_root: Path) -> List[str]:
    pack_root = pack_root.resolve()
    for sub in ("images", "images_4", "images_2"):
        d = pack_root / sub
        if d.is_dir():
            return sorted(
                p.stem for p in d.iterdir() if p.suffix.lower() in _IMAGE_EXTS
            )
    raise FileNotFoundError(f"No images/ in {pack_root}")
