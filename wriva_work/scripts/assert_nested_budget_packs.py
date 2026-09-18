#!/usr/bin/env python3
"""
Assert Neil nested-budget invariants across 100% / 90% / 75% packs:

  - transforms_val.json and transforms_test.json are identical across packs
  - train_75 ⊂ train_90 ⊂ train_100 (lexicographic first-k nesting)
  - only |train| differs between budgets

Exit 0 on success; non-zero with a clear message on failure.

  python assert_nested_budget_packs.py \\
    --pack100 .../t02_v01_s00_input_nested_100 \\
    --pack90  .../t02_v01_s00_input_nested_90 \\
    --pack75  .../t02_v01_s00_input_nested_75
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set


def load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def frame_stems(data: Dict[str, Any]) -> List[str]:
    return [Path(str(fr.get("file_path", ""))).name for fr in data.get("frames") or []]


def filenames_from_merged(pack: Path, key: str) -> List[str]:
    data = load_json(pack / "transforms.json")
    if key not in data:
        raise SystemExit(f"{pack}/transforms.json missing {key}")
    return [Path(str(p)).name for p in data[key]]


def identical_transforms(a: Path, b: Path, name: str) -> None:
    da = (a / name).read_text(encoding="utf-8")
    db = (b / name).read_text(encoding="utf-8")
    if da != db:
        raise SystemExit(f"{name} differs between\n  {a}\n  {b}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack100", type=Path, required=True)
    ap.add_argument("--pack90", type=Path, required=True)
    ap.add_argument("--pack75", type=Path, required=True)
    ap.add_argument(
        "--allow-train-includes-eval",
        action="store_true",
        help="Reconstruction packs: val/test stems are also listed in train_filenames",
    )
    args = ap.parse_args()

    packs = {
        "100": args.pack100.resolve(),
        "90": args.pack90.resolve(),
        "75": args.pack75.resolve(),
    }
    for label, p in packs.items():
        if not p.is_dir():
            raise SystemExit(f"Missing pack{label}: {p}")

    # Val/test byte-identical across all three
    for name in ("transforms_val.json", "transforms_test.json"):
        identical_transforms(packs["100"], packs["90"], name)
        identical_transforms(packs["100"], packs["75"], name)

    train: Dict[str, Set[str]] = {}
    for label, p in packs.items():
        stems = set(filenames_from_merged(p, "train_filenames"))
        train[label] = stems
        val = set(filenames_from_merged(p, "val_filenames"))
        test = set(filenames_from_merged(p, "test_filenames"))
        if val & test:
            raise SystemExit(f"pack{label}: val/test stems overlap")
        if args.allow_train_includes_eval:
            if not val.issubset(stems) or not test.issubset(stems):
                raise SystemExit(
                    f"pack{label}: train-includes-eval expected val∪test ⊆ train"
                )
            man = p / "split_manifest_v2.json"
            if man.is_file() and not load_json(man).get("train_includes_eval"):
                raise SystemExit(f"pack{label}: manifest missing train_includes_eval=true")
        elif stems & val or stems & test:
            raise SystemExit(f"pack{label}: train/val/test stems overlap")
        print(
            f"pack{label}: train={len(stems)} val={len(val)} test={len(test)}  "
            f"train∩test={len(stems & test)} ({p.name})"
        )

    if not train["90"].issubset(train["100"]):
        missing = sorted(train["90"] - train["100"])
        raise SystemExit(f"train_90 not subset of train_100; extras: {missing[:5]}")
    if not train["75"].issubset(train["90"]):
        missing = sorted(train["75"] - train["90"])
        raise SystemExit(f"train_75 not subset of train_90; extras: {missing[:5]}")
    if not (len(train["75"]) < len(train["90"]) < len(train["100"])):
        raise SystemExit(
            f"Expected |train75| < |train90| < |train100|; got "
            f"{len(train['75'])}, {len(train['90'])}, {len(train['100'])}"
        )

    # Manifest subset tags when present
    for label, frac in (("90", 0.90), ("75", 0.75)):
        man = packs[label] / "split_manifest_v2.json"
        if man.is_file():
            tag = load_json(man).get("train_subset_tag") or {}
            got = tag.get("train_subset_fraction")
            if got is not None and abs(float(got) - frac) > 1e-9:
                raise SystemExit(f"pack{label}: expected subset fraction {frac}, got {got}")

    mode = "train-includes-eval reconstruction" if args.allow_train_includes_eval else "true holdout"
    print(f"OK: nested budget invariants hold ({mode}; identical val/test; 75 ⊂ 90 ⊂ 100 train).")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
