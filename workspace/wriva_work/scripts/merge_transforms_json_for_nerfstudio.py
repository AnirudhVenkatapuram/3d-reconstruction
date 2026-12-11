#!/usr/bin/env python3
"""
Write transforms.json by merging transforms_train + val + test in a locked pack.

Use when an older generate_locked_splits run omitted transforms.json and Nerfstudio fails with:
  FileNotFoundError: 'transforms.json'

Usage:
  python merge_transforms_json_for_nerfstudio.py /path/to/pack_locked_v2_100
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
    ap.add_argument("pack_dir", type=Path, help="Pack with transforms_train/val/test.json")
    args = ap.parse_args()
    d = args.pack_dir.resolve()
    base: Dict[str, Any] = {}
    frames: List[Dict[str, Any]] = []
    for name in ("transforms_train.json", "transforms_val.json", "transforms_test.json"):
        p = d / name
        if not p.is_file():
            raise SystemExit(f"Missing {p}")
        part = json.loads(p.read_text(encoding="utf-8"))
        if not base:
            base = {k: v for k, v in part.items() if k != "frames"}
        frames.extend(part.get("frames") or [])
    train = json.loads((d / "transforms_train.json").read_text(encoding="utf-8")).get("frames") or []
    val = json.loads((d / "transforms_val.json").read_text(encoding="utf-8")).get("frames") or []
    test = json.loads((d / "transforms_test.json").read_text(encoding="utf-8")).get("frames") or []

    out = dict(base)
    out["frames"] = sorted(frames, key=stem_name)
    out["train_filenames"] = [str(fr["file_path"]) for fr in train]
    out["val_filenames"] = [str(fr["file_path"]) for fr in val]
    out["test_filenames"] = [str(fr["file_path"]) for fr in test]
    (d / "transforms.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {d / 'transforms.json'} ({len(frames)} frames + explicit split filename lists)")


if __name__ == "__main__":
    main()
