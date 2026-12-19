#!/usr/bin/env python3
"""
Prepare a VGGT inference bundle from a locked WRIVA pack with explicit splits.

Writes ``<pack>/vggt_bundle/`` (or ``-o`` path) with images/, image_list.txt,
split_lists.json, and optional wriva_transforms_npz.npz.

Usage:
  python prepare_vggt_locked_pack.py /scratch/.../t02_v01_s00_input_locked_v2_100
  python prepare_vggt_locked_pack.py PACK --train-only-images
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
# Prefer in-repo path (jhapl-nerf/scripts/vggt/...). Fall back to monorepo layout
# where this file lived under nerf/wriva_work/scripts.
_CANDIDATES = (
    REPO_ROOT / "scripts" / "vggt" / "prepare_vggt_from_transforms.py",
    REPO_ROOT / "github" / "jhapl-nerf" / "scripts" / "vggt" / "prepare_vggt_from_transforms.py",
)
VGGT_PREP = next((p for p in _CANDIDATES if p.is_file()), _CANDIDATES[0])


def load_splits(pack: Path) -> tuple[list[str], list[str], list[str]]:
    merged = json.loads((pack / "transforms.json").read_text(encoding="utf-8"))
    train = [Path(p).name for p in merged.get("train_filenames", [])]
    val = [Path(p).name for p in merged.get("val_filenames", [])]
    test = [Path(p).name for p in merged.get("test_filenames", [])]
    if not train:
        manifest = json.loads((pack / "split_manifest_v2.json").read_text(encoding="utf-8"))
        for fr in manifest["frames"]:
            name = Path(fr["file_path"]).name
            if fr["split"] == "train":
                train.append(name)
            elif fr["split"] == "val":
                val.append(name)
            else:
                test.append(name)
    return sorted(train), sorted(val), sorted(test)


def symlink_images(pack: Path, out: Path, names: list[str]) -> None:
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    rel_names = []
    for name in names:
        src = pack / "images" / name
        dst = img_out / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())
        rel_names.append(f"images/{name}")
    (out / "image_list.txt").write_text("\n".join(rel_names) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack_dir", type=Path, help="Locked WRIVA pack")
    ap.add_argument("-o", "--out-dir", dest="out", type=Path, default=None, help="Output bundle (default: <pack>/vggt_bundle)")
    ap.add_argument(
        "--train-only-images",
        action="store_true",
        help="Include only training images in bundle (train-only VGGT inference)",
    )
    args = ap.parse_args()

    pack = args.pack_dir.resolve()
    out = args.out or (pack / "vggt_bundle")
    train, val, test = load_splits(pack)
    out.mkdir(parents=True, exist_ok=True)

    if args.train_only_images:
        symlink_images(pack, out, train)
        meta = {"source_pack": str(pack), "n_frames": len(train), "train_only": True}
        (out / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    else:
        if not VGGT_PREP.is_file():
            raise SystemExit(f"Missing {VGGT_PREP}")
        subprocess.check_call(
            [sys.executable, str(VGGT_PREP), str(pack), "-o", str(out), "--symlink", "--npz"],
            cwd=str(REPO_ROOT),
        )

    split_meta = {"train": train, "val": val, "test": test}
    (out / "split_lists.json").write_text(json.dumps(split_meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote VGGT bundle at {out} ({len(train)} train / {len(val)} val / {len(test)} test)")


if __name__ == "__main__":
    main()
