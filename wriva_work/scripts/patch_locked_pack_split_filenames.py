#!/usr/bin/env python3
"""
Add Nerfstudio-compatible explicit split lists to transforms.json in a locked pack.

Nerfstudio's NerfstudioDataParser reads only transforms.json; if train_filenames /
val_filenames / test_filenames are present, it uses those indices and does NOT
apply eval_mode=fraction on the merged frame list.

Use after generate_locked_splits (or on an existing pack that has
transforms_train.json, transforms_val.json, transforms_test.json).

Usage:
  python patch_locked_pack_split_filenames.py /path/to/t02_v01_s00_input_locked_v2_100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def stem_name(frame: Dict[str, Any]) -> str:
    return Path(str(frame.get("file_path", ""))).name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack_dir", type=Path, help="Locked pack root")
    args = ap.parse_args()
    d = args.pack_dir.resolve()
    base: Dict[str, Any] = {}
    train_f: List[Dict[str, Any]] = []
    val_f: List[Dict[str, Any]] = []
    test_f: List[Dict[str, Any]] = []
    for name, bucket in (
        ("transforms_train.json", train_f),
        ("transforms_val.json", val_f),
        ("transforms_test.json", test_f),
    ):
        p = d / name
        if not p.is_file():
            raise SystemExit(f"Missing {p}")
        part = json.loads(p.read_text(encoding="utf-8"))
        if not base:
            base = {k: v for k, v in part.items() if k != "frames"}
        bucket.extend(part.get("frames") or [])

    all_frames = sorted(train_f + val_f + test_f, key=stem_name)
    out = dict(base)
    out["frames"] = all_frames
    out["train_filenames"] = [str(fr["file_path"]) for fr in train_f]
    out["val_filenames"] = [str(fr["file_path"]) for fr in val_f]
    out["test_filenames"] = [str(fr["file_path"]) for fr in test_f]

    out_path = d / "transforms.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path} ({len(all_frames)} frames; "
        f"train={len(train_f)} val={len(val_f)} test={len(test_f)})"
    )


if __name__ == "__main__":
    main()
