#!/usr/bin/env python3
"""
Copy GT|pred eval composites from scratch metrics dirs into a local
assets root (default: $FAILURE_TAXONOMY_ROOT, else refuse the in-repo path)
as {method}_image_{stem}_gt_pred.png

Stem order is taken from a metrics JSON per_image list (same order as eval_img_NNNN.png).

Examples:
  # Panels include WRIVA GT — keep outside the git tree
  export FAILURE_TAXONOMY_ROOT=$HOME/nerf/local_artifacts/failure_taxonomy

  # Published 100% table panels (full-capture factorial; pack path may still say train_incl_test)
  python curate_failure_taxonomy_panels.py \\
    --pack /scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100_train_incl_test \\
    --label train_incl_test --out-protocol 100pct \\
    --stems image_000095 image_000096

  # 90% interleaved
  python curate_failure_taxonomy_panels.py \\
    --pack /scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100_interleaved \\
    --label interleaved --out-protocol interleaved \\
    --stems image_000010 image_000070
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

METHODS = (
    "nerfacto",
    "splatfacto",
    "colmap_nerf",
    "colmap_splat",
    "vggt_nerf",
    "vggt_splat",
    "fsgr",
)


def metrics_dir(pack: Path) -> Path:
    return pack / "metrics_eval_locked_v2_explicit_split"


def load_stem_index(metrics_json: Path) -> Dict[str, int]:
    data = json.loads(metrics_json.read_text(encoding="utf-8"))
    per = data.get("per_image") or []
    out: Dict[str, int] = {}
    for i, row in enumerate(per):
        stem = str(row.get("image_stem") or "")
        if stem:
            out[stem] = i
    if not out:
        raise SystemExit(f"No image_stem entries in {metrics_json}")
    return out


def pick_metrics_json(met_root: Path, method: str, label: str) -> Optional[Path]:
    pattern = f"{method}_explicit_{label}_*.json"
    cands = [
        p
        for p in sorted(met_root.glob(pattern))
        if "_with_dreamsim" not in p.name
    ]
    return cands[-1] if cands else None


def pick_render_dir(met_root: Path, method: str, label: str) -> Optional[Path]:
    """Prefer the newest render dir that has a full set of eval_img_*.png."""
    cands = sorted(met_root.glob(f"renders_{method}_explicit_{label}_*"))
    best: Optional[Path] = None
    best_n = -1
    for d in cands:
        n = len(list(d.glob("eval_img_*.png")))
        if n >= best_n:
            best, best_n = d, n
    return best


def resolve_stem_map(met_root: Path, label: str) -> Dict[str, int]:
    for method in METHODS:
        mj = pick_metrics_json(met_root, method, label)
        if mj is not None:
            return load_stem_index(mj)
    raise SystemExit(f"No metrics JSON found under {met_root} for label={label}")


def curate(
    pack: Path,
    label: str,
    out_protocol: str,
    stems: List[str],
    methods: Tuple[str, ...],
    assets_root: Path,
    dry_run: bool,
) -> List[Tuple[str, Path, Path]]:
    met_root = metrics_dir(pack)
    if not met_root.is_dir():
        raise SystemExit(f"Missing metrics dir: {met_root}")
    stem_to_idx = resolve_stem_map(met_root, label)
    out_dir = assets_root / out_protocol
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    copied: List[Tuple[str, Path, Path]] = []
    for method in methods:
        rdir = pick_render_dir(met_root, method, label)
        if rdir is None:
            print(f"WARN: no render dir for {method} label={label}")
            continue
        for stem in stems:
            if stem not in stem_to_idx:
                print(f"WARN: stem {stem} not in metrics for {method}")
                continue
            idx = stem_to_idx[stem]
            src = rdir / f"eval_img_{idx:04d}.png"
            if not src.is_file():
                print(f"WARN: missing {src}")
                continue
            dst = out_dir / f"{method}_{stem}_gt_pred.png"
            print(f"{src} -> {dst}")
            if not dry_run:
                shutil.copy2(src, dst)
            copied.append((method, src, dst))
    return copied


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True, help="Nerfstudio pack root on scratch")
    ap.add_argument("--label", type=str, required=True, help="MATRIX_LABEL used in metrics/render dir names")
    ap.add_argument(
        "--out-protocol",
        type=str,
        required=True,
        help="Subdir under the assets root (e.g. 100pct, interleaved)",
    )
    ap.add_argument("--stems", nargs="+", required=True, help="image_stem values to curate")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        help="Method name prefixes (default: all 7 rows)",
    )
    ap.add_argument(
        "--assets-root",
        type=Path,
        default=None,
        help="Output root (default: $FAILURE_TAXONOMY_ROOT). Not written into the git tree by default.",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[2]
    env_root = os.environ.get("FAILURE_TAXONOMY_ROOT")
    if args.assets_root is not None:
        assets_root = args.assets_root
    elif env_root:
        assets_root = Path(env_root)
    else:
        raise SystemExit(
            "Set FAILURE_TAXONOMY_ROOT or pass --assets-root to a path outside the git tree "
            "(GT halves include WRIVA imagery and are not shipped in-repo). "
            f"Example: export FAILURE_TAXONOMY_ROOT={Path.home()}/nerf/local_artifacts/failure_taxonomy"
        )
    assets_root = assets_root.resolve()
    try:
        assets_root.relative_to(repo.resolve())
    except ValueError:
        pass
    else:
        raise SystemExit(
            f"Refusing to write GT|pred panels under the repo ({assets_root}). "
            "Use FAILURE_TAXONOMY_ROOT / --assets-root outside the git tree."
        )

    copied = curate(
        pack=args.pack.resolve(),
        label=args.label,
        out_protocol=args.out_protocol,
        stems=args.stems,
        methods=tuple(args.methods),
        assets_root=assets_root,
        dry_run=args.dry_run,
    )
    print(f"Done: {len(copied)} panels -> {assets_root / args.out_protocol}")


if __name__ == "__main__":
    main()
