#!/usr/bin/env python3
"""Export WRIVA scene to Nerfstudio layout: ``images/`` + ``transforms.json``."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from metadata_math import intrinsics_to_nerf_frame, pair_metadata_to_input_images  # noqa: E402
from wriva_paths import add_scene_args, resolve_scene  # noqa: E402


def _mean_ref_lla(metas: List[Dict[str, Any]]) -> Tuple[float, float, float]:
    lats, lons, alts = [], [], []
    for m in metas:
        ex = m.get("extrinsics") or {}
        if ex.get("lat") is None:
            continue
        lats.append(float(ex["lat"]))
        lons.append(float(ex["lon"]))
        alts.append(float(ex["alt"]))
    if not lats:
        raise ValueError("No non-null extrinsics.lat/lon/alt in metadata; cannot set ENU origin.")
    return sum(lats) / len(lats), sum(lons) / len(lons), sum(alts) / len(alts)


def export_pack(
    scene_root: Path,
    out_dir: Path,
    mode: str,
    ref_latlonalt: Tuple[float, float, float] | None = None,
    wriva_scene: str | None = None,
) -> None:
    sp = resolve_scene(scene_root, mode)  # type: ignore[arg-type]
    pairs = pair_metadata_to_input_images(sp.metadata_dir, sp.images_dir)
    metas = [m for m, _ in pairs]
    if ref_latlonalt is None:
        ref = _mean_ref_lla(metas)
    else:
        ref = ref_latlonalt

    out_dir = out_dir.resolve()
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    frames: List[Dict[str, Any]] = []
    for meta, src in pairs:
        md = dict(meta)
        md["_wriva_ref_lla"] = ref
        dst_name = src.name
        frame = intrinsics_to_nerf_frame(md, dst_name)
        dst = img_out / dst_name
        if not dst.exists() or dst.resolve() != src.resolve():
            shutil.copy2(src, dst)
        frames.append(frame)

    scene_tag = wriva_scene or sp.scene_root.name
    bundle: Dict[str, Any] = {
        "frames": frames,
        "wriva_origin_lat_lon_alt": list(ref),
        "wriva_scene": scene_tag,
        "wriva_mode": mode,
    }
    (out_dir / "transforms.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_scene_args(p)
    p.add_argument(
        "-o",
        "--out",
        type=Path,
        required=True,
        help="Output directory (will contain images/ and transforms.json)",
    )
    p.add_argument(
        "--ref-lat",
        type=float,
        default=None,
        help="Override ENU origin latitude (default: mean of frame positions)",
    )
    p.add_argument("--ref-lon", type=float, default=None)
    p.add_argument("--ref-alt", type=float, default=None)
    p.add_argument("--wriva-scene", type=str, default=None, help="Tag written into transforms.json")
    args = p.parse_args()
    ref = None
    if args.ref_lat is not None:
        if args.ref_lon is None or args.ref_alt is None:
            p.error("--ref-lat/--ref-lon/--ref-alt must be given together")
        ref = (args.ref_lat, args.ref_lon, args.ref_alt)
    export_pack(args.scene, args.out, args.mode, ref_latlonalt=ref, wriva_scene=args.wriva_scene)
    print(f"Wrote {args.out / 'transforms.json'} ({len(json.loads((args.out / 'transforms.json').read_text())['frames'])} frames)")


if __name__ == "__main__":
    main()
