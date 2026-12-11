#!/usr/bin/env python3
"""
Build manifest-locked Nerfstudio packs from a single transforms.json + images/.

Writes:
  - split_manifest_v2.json  (stems, split assignment, optional 75% train subset)
  - transforms_train.json, transforms_val.json, transforms_test.json

The merged `transforms.json` includes `train_filenames` / `val_filenames` /
`test_filenames` so Nerfstudio’s dataparser locks splits (see
`patch_locked_pack_split_filenames.py`). Older packs without those keys can be
patched without regenerating images.

75% capture budget: same val/test JSONs; transforms_train.json lists only a
deterministic subset of the full training pool (see --train-subset-fraction).

Usage:
  python generate_locked_splits.py /path/to/pack \\
    --out /path/to/pack_locked_100 \\
    --test-fraction 0.1 --val-fraction 0.05 --seed 0

  python generate_locked_splits.py /path/to/pack \\
    --out /path/to/pack_locked_75_train \\
    --test-fraction 0.1 --val-fraction 0.05 --seed 0 \\
    --train-subset-fraction 0.75

The second run must use the *same* --test-fraction, --val-fraction, and --seed
as the first so val/test stems match; only train list shrinks.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple


def stem_name(frame: Dict[str, Any]) -> str:
    return Path(str(frame.get("file_path", ""))).name


def copy_top_level_without_frames(data: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in data.items() if k != "frames"}


def partition_frames(
    ordered_frames: List[Dict[str, Any]],
    test_fraction: float,
    val_fraction: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split ordered list into train, val, test by contiguous tail fractions."""
    n = len(ordered_frames)
    if n == 0:
        return [], [], []
    n_test = max(1, min(n - 2, int(math.floor(n * test_fraction)))) if n >= 3 else max(1, min(n, int(math.ceil(n * test_fraction))))
    n_val = max(0, min(n - n_test - 1, int(math.floor(n * val_fraction))))
    if n_test + n_val >= n:
        n_val = max(0, n - n_test - 1)
    n_train = n - n_test - n_val
    if n_train < 1:
        # Too few images: everything train, no eval
        return ordered_frames, [], []
    train_f = ordered_frames[:n_train]
    val_f = ordered_frames[n_train : n_train + n_val]
    test_f = ordered_frames[n_train + n_val :]
    return train_f, val_f, test_f


def partition_frames_interleaved(
    ordered_frames: List[Dict[str, Any]],
    test_fraction: float,
    val_fraction: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Interleaved holdout: every stride-th frame → test, nearby predecessors → val,
    remainder → train. Easier than contiguous-tail (interpolation-like).
    """
    n = len(ordered_frames)
    if n == 0:
        return [], [], []
    n_test = max(1, min(n - 2, int(math.floor(n * test_fraction)))) if n >= 3 else max(1, min(n, int(math.ceil(n * test_fraction))))
    n_val = max(0, min(n - n_test - 1, int(math.floor(n * val_fraction))))
    if n_test + n_val >= n:
        n_val = max(0, n - n_test - 1)
    if n - n_test - n_val < 1:
        return ordered_frames, [], []

    stride = max(1, n // n_test)
    test_idx: List[int] = []
    for i in range(stride - 1, n, stride):
        test_idx.append(i)
        if len(test_idx) >= n_test:
            break
    # If still short (edge cases), fill from the end skipping taken.
    taken = set(test_idx)
    if len(test_idx) < n_test:
        for i in range(n - 1, -1, -1):
            if i in taken:
                continue
            test_idx.append(i)
            taken.add(i)
            if len(test_idx) >= n_test:
                break
    test_idx = sorted(test_idx[:n_test])
    taken = set(test_idx)

    # Val: prefer the frame immediately before each test frame (nearby).
    val_idx: List[int] = []
    for ti in test_idx:
        cand = ti - 1
        if cand >= 0 and cand not in taken:
            val_idx.append(cand)
            taken.add(cand)
        if len(val_idx) >= n_val:
            break
    if len(val_idx) < n_val:
        for i in range(n):
            if i in taken:
                continue
            val_idx.append(i)
            taken.add(i)
            if len(val_idx) >= n_val:
                break
    val_idx = sorted(val_idx[:n_val])
    taken = set(test_idx) | set(val_idx)
    train_idx = [i for i in range(n) if i not in taken]

    train_f = [ordered_frames[i] for i in train_idx]
    val_f = [ordered_frames[i] for i in val_idx]
    test_f = [ordered_frames[i] for i in test_idx]
    return train_f, val_f, test_f


def subset_train_stems_sorted(train_frames: List[Dict[str, Any]], fraction: float) -> List[Dict[str, Any]]:
    """Deterministic fraction of train: sort by stem, take first ceil(fraction * n)."""
    if not train_frames:
        return []
    sorted_f = sorted(train_frames, key=stem_name)
    k = max(1, int(math.ceil(len(sorted_f) * fraction)))
    k = min(k, len(sorted_f))
    return sorted_f[:k]


def write_transforms_json(path: Path, base: Dict[str, Any], frames: List[Dict[str, Any]]) -> None:
    out = copy_top_level_without_frames(base)
    out["frames"] = frames
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack_dir", type=Path, help="Nerfstudio pack with transforms.json and images/")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (created)")
    ap.add_argument("--test-fraction", type=float, default=0.1, help="Fraction of frames for test (default 0.1)")
    ap.add_argument("--val-fraction", type=float, default=0.05, help="Fraction for val (default 0.05)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for shuffled split mode and 75%% subset")
    ap.add_argument(
        "--split-mode",
        choices=("sorted", "shuffled", "interleaved"),
        default="sorted",
        help=(
            "sorted: contiguous-tail by stem; shuffled: permute with --seed then contiguous; "
            "interleaved: every Nth → test, nearby → val (easier holdout)"
        ),
    )
    ap.add_argument(
        "--train-subset-fraction",
        type=float,
        default=None,
        help="If set (e.g. 0.75), train split uses only this fraction of train frames (capture stress)",
    )
    ap.add_argument(
        "--train-includes-eval",
        action="store_true",
        help=(
            "Upper-bound / leak experiment: keep val_filenames and test_filenames unchanged, "
            "but set train_filenames = train ∪ val ∪ test so the model sees eval views"
        ),
    )
    ap.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy required images from pack_dir/images to out/images (default: symlink if same filesystem)",
    )
    ap.add_argument(
        "--no-images",
        action="store_true",
        help="Only write JSON + manifest; do not copy/symlink images (use when paths are shared)",
    )
    args = ap.parse_args()

    pack_dir = args.pack_dir.resolve()
    transforms_path = pack_dir / "transforms.json"
    if not transforms_path.is_file():
        raise SystemExit(f"Missing {transforms_path}")

    data = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames: List[Dict[str, Any]] = list(data.get("frames") or [])
    if not frames:
        raise SystemExit("transforms.json has no frames")

    sorted_frames = sorted(frames, key=stem_name)

    if args.split_mode == "sorted":
        train_full, val_frames, test_frames = partition_frames(
            sorted_frames, args.test_fraction, args.val_fraction
        )
    elif args.split_mode == "interleaved":
        train_full, val_frames, test_frames = partition_frames_interleaved(
            sorted_frames, args.test_fraction, args.val_fraction
        )
    else:
        rng = random.Random(args.seed)
        shuf = sorted_frames.copy()
        rng.shuffle(shuf)
        train_full, val_frames, test_frames = partition_frames(shuf, args.test_fraction, args.val_fraction)

    train_subset_tag: Dict[str, Any] = {}
    train_frames = train_full
    if args.train_subset_fraction is not None:
        frac = args.train_subset_fraction
        if not 0 < frac <= 1:
            raise SystemExit("--train-subset-fraction must be in (0, 1]")
        train_frames = subset_train_stems_sorted(train_full, frac)
        train_subset_tag = {
            "train_subset_fraction": frac,
            "train_subset_rule": "lexicographic_stem_sort_then_first_k",
            "train_full_count": len(train_full),
            "train_subset_count": len(train_frames),
        }

    train_includes_eval = bool(args.train_includes_eval)
    eval_only_stems: List[str] = []
    if train_includes_eval:
        # Keep eval lists unchanged; expand train pool to include val+test (intentional leak).
        by_stem = {stem_name(fr): fr for fr in train_frames + val_frames + test_frames}
        eval_only_stems = [stem_name(fr) for fr in val_frames + test_frames]
        train_frames = [by_stem[s] for s in sorted(by_stem.keys())]

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_out = out_dir / "images"
    if not args.no_images:
        img_out.mkdir(parents=True, exist_ok=True)
        src_img = pack_dir / "images"
        if not src_img.is_dir():
            raise SystemExit(f"Missing images dir: {src_img}")
        needed = set()
        for fr in train_frames + val_frames + test_frames:
            needed.add(Path(str(fr["file_path"])).name)
        for name in sorted(needed):
            s = src_img / name
            if not s.is_file():
                raise FileNotFoundError(f"Missing image: {s}")
            d = img_out / name
            if d.exists() or d.is_symlink():
                continue
            if args.copy_images:
                shutil.copy2(s, d)
            else:
                try:
                    d.symlink_to(s.resolve())
                except OSError:
                    shutil.copy2(s, d)

    write_transforms_json(out_dir / "transforms_train.json", data, train_frames)
    write_transforms_json(out_dir / "transforms_val.json", data, val_frames)
    write_transforms_json(out_dir / "transforms_test.json", data, test_frames)

    # Merged transforms.json: include train/val/test_filenames so Nerfstudio's dataparser
    # uses explicit splits (see nerfstudio_dataparser.py) instead of eval_mode=fraction.
    # Deduplicate frames by stem (train-includes-eval would otherwise triple-list eval frames).
    seen_stems: set = set()
    all_frames_merged: List[Dict[str, Any]] = []
    for fr in sorted(train_frames + val_frames + test_frames, key=stem_name):
        st = stem_name(fr)
        if st in seen_stems:
            continue
        seen_stems.add(st)
        all_frames_merged.append(fr)
    merged: Dict[str, Any] = copy_top_level_without_frames(data)
    merged["frames"] = all_frames_merged
    merged["train_filenames"] = [str(fr["file_path"]) for fr in train_frames]
    merged["val_filenames"] = [str(fr["file_path"]) for fr in val_frames]
    merged["test_filenames"] = [str(fr["file_path"]) for fr in test_frames]
    (out_dir / "transforms.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    manifest: Dict[str, Any] = {
        "version": 2,
        "source_pack": str(pack_dir),
        "output_pack": str(out_dir),
        "split_mode": args.split_mode,
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "val_fraction": args.val_fraction,
        "train_subset_tag": train_subset_tag,
        "train_includes_eval": train_includes_eval,
        "eval_stems_also_in_train": eval_only_stems if train_includes_eval else [],
        "frames": [],
    }
    # Manifest "split" reflects eval role for val/test; train list may also contain those stems
    # when train_includes_eval is set (documented in train_includes_eval / eval_stems_also_in_train).
    seen_eval = {stem_name(fr) for fr in val_frames + test_frames}
    for fr in train_frames:
        st = stem_name(fr)
        if train_includes_eval and st in seen_eval:
            continue  # recorded under val/test below; also listed in eval_stems_also_in_train
        manifest["frames"].append(
            {"stem": st, "split": "train", "file_path": fr.get("file_path")}
        )
    for split_name, group in ("val", val_frames), ("test", test_frames):
        for fr in group:
            manifest["frames"].append(
                {
                    "stem": stem_name(fr),
                    "split": split_name,
                    "file_path": fr.get("file_path"),
                }
            )

    (out_dir / "split_manifest_v2.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {out_dir}")
    print(f"  train={len(train_frames)} val={len(val_frames)} test={len(test_frames)}")
    if train_includes_eval:
        print(f"  train_includes_eval=1 (eval stems also in train_filenames: {len(eval_only_stems)})")
    print(f"  manifest: {out_dir / 'split_manifest_v2.json'}")


if __name__ == "__main__":
    main()
