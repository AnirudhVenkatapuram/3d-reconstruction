"""Resolve WRIVA challenge folder layouts (``input`` / ``inputs``, reference TA2 metadata)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple

Mode = Literal["input", "reference"]


@dataclass(frozen=True)
class WrivaScenePaths:
    scene_root: Path
    mode: Mode
    images_dir: Path
    metadata_dir: Path


def _single_child_dir(path: Path) -> Optional[Path]:
    if not path.is_dir():
        return None
    subs = [p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")]
    return subs[0] if len(subs) == 1 else None


def normalize_scene_root(root: Path) -> Path:
    """
    If ``root`` is a zip-style wrapper with a single child (e.g. ``t02_.../``),
    return that child when it looks like a scene (has ``input`` or ``images``).
    """
    child = _single_child_dir(root)
    if child is not None:
        if (child / "input").is_dir() or (child / "images").is_dir():
            return child
    return root


def resolve_input_images_dir(scene_root: Path) -> Path:
    inp = scene_root / "input"
    if (inp / "images").is_dir():
        return inp / "images"
    if (scene_root / "images").is_dir():
        return scene_root / "images"
    if (scene_root / "inputs" / "images").is_dir():
        return scene_root / "inputs" / "images"
    raise FileNotFoundError(f"No images/ under {scene_root} (expected input/images or images).")


def resolve_metadata_dir(scene_root: Path, mode: Mode) -> Path:
    """
    ``input``: ``input/metadata`` (challenge placeholders) or ``reference/ta2_metadata`` if you
    symlink/copy TA2 poses next to the scene.

    ``reference``: prefer ``reference/ta2_metadata``, else ``reference/metadata``.
    """
    if mode == "reference":
        ta2 = scene_root / "reference" / "ta2_metadata"
        ref_meta = scene_root / "reference" / "metadata"
        if ta2.is_dir() and any(ta2.glob("*.json")):
            return ta2
        if ref_meta.is_dir() and any(ref_meta.glob("*.json")):
            return ref_meta
        raise FileNotFoundError(f"No reference/ta2_metadata or reference/metadata under {scene_root}")

    # mode == "input"
    im = scene_root / "input" / "metadata"
    ta2 = scene_root / "reference" / "ta2_metadata"
    if ta2.is_dir() and any(ta2.glob("*.json")):
        return ta2
    if im.is_dir() and any(im.glob("*.json")):
        return im
    raise FileNotFoundError(
        f"No metadata for --mode input: expected reference/ta2_metadata or input/metadata under {scene_root}"
    )


def resolve_scene(scene_root: Path, mode: Mode) -> WrivaScenePaths:
    root = normalize_scene_root(scene_root.resolve())
    images_dir = resolve_input_images_dir(root)
    metadata_dir = resolve_metadata_dir(root, mode)
    return WrivaScenePaths(scene_root=root, mode=mode, images_dir=images_dir, metadata_dir=metadata_dir)


def add_scene_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("scene", type=Path, help="Path to unpacked WRIVA scene directory")
    p.add_argument(
        "--mode",
        choices=("input", "reference"),
        default="input",
        help="input: train images + TA2/reference metadata; reference: reference subtree",
    )
