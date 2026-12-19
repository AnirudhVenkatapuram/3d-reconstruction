#!/usr/bin/env python3
"""Build modality-aware train/val/test splits for SSAS packs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .loader import _stem_from_frame, enrich_pack_frames, load_frame_metadata_from_scene


def _copy_top(data: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in data.items() if k != "frames"}


def _sorted_frames(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(frames, key=_stem_from_frame)


def build_splits(
    pack_root: Path,
    profile: str,
    *,
    val_fraction: float = 0.05,
    scene_root: Path | None = None,
) -> Dict[str, Any]:
    """
    Profiles:
      cross_altitude: train=ground, val=small ground holdout, test=airborne (+ security at test if no airborne)
      overlap: ground-only lexicographic 85/5/10 style split
    """
    pack_root = pack_root.resolve()
    if scene_root is not None:
        enrich_pack_frames(pack_root, scene_root)

    data = json.loads((pack_root / "transforms.json").read_text(encoding="utf-8"))
    frames = data.get("frames") or []
    if not frames:
        raise ValueError(f"No frames in {pack_root / 'transforms.json'}")

    ground: List[Dict[str, Any]] = []
    airborne: List[Dict[str, Any]] = []
    security: List[Dict[str, Any]] = []
    other: List[Dict[str, Any]] = []

    for fr in frames:
        t = (fr.get("wriva_type") or "unknown").lower()
        if t == "ground":
            ground.append(fr)
        elif t == "airborne":
            airborne.append(fr)
        elif t == "security":
            security.append(fr)
        else:
            other.append(fr)

    ground = _sorted_frames(ground)
    airborne = _sorted_frames(airborne)
    security = _sorted_frames(security)

    if profile == "cross_altitude":
        n_g = len(ground)
        if n_g < 2:
            raise ValueError("cross_altitude needs at least 2 ground frames for train/val")
        n_val = max(1, min(n_g - 1, int(math.floor(n_g * val_fraction))))
        train_f = ground[:-n_val] if n_val < n_g else ground[: max(1, n_g - 1)]
        val_f = ground[-n_val:]
        test_f = airborne if airborne else security
        if not test_f:
            raise ValueError("cross_altitude needs airborne or security test frames")
    elif profile == "overlap":
        pool = _sorted_frames(ground + other)
        n = len(pool)
        n_test = max(1, min(n - 2, int(math.floor(n * 0.10))))
        n_val = max(0, min(n - n_test - 1, int(math.floor(n * val_fraction))))
        n_train = n - n_test - n_val
        if n_train < 1:
            train_f, val_f, test_f = pool, [], []
        else:
            train_f = pool[:n_train]
            val_f = pool[n_train : n_train + n_val]
            test_f = pool[n_train + n_val :]
    else:
        raise ValueError(f"Unknown profile {profile!r}")

    base = _copy_top(data)
    manifest = {
        "version": "ssas_split_v1",
        "profile": profile,
        "train_stems": [_stem_from_frame(f) for f in train_f],
        "val_stems": [_stem_from_frame(f) for f in val_f],
        "test_stems": [_stem_from_frame(f) for f in test_f],
        "counts": {"train": len(train_f), "val": len(val_f), "test": len(test_f)},
    }

    for name, part in (
        ("transforms_train.json", train_f),
        ("transforms_val.json", val_f),
        ("transforms_test.json", test_f),
    ):
        out = dict(base)
        out["frames"] = part
        (pack_root / name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    all_frames = _sorted_frames(train_f + val_f + test_f)
    merged = dict(base)
    merged["frames"] = all_frames
    merged["train_filenames"] = [str(fr["file_path"]) for fr in train_f]
    merged["val_filenames"] = [str(fr["file_path"]) for fr in val_f]
    merged["test_filenames"] = [str(fr["file_path"]) for fr in test_f]
    (pack_root / "transforms.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    (pack_root / "split_manifest_ssas.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True, help="Nerfstudio pack root")
    p.add_argument(
        "--profile",
        choices=("cross_altitude", "overlap"),
        required=True,
    )
    p.add_argument("--scene", type=Path, default=None, help="Tier1 scene to pull wriva_type from")
    p.add_argument("--val-fraction", type=float, default=0.05)
    args = p.parse_args()
    m = build_splits(args.pack, args.profile, val_fraction=args.val_fraction, scene_root=args.scene)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
