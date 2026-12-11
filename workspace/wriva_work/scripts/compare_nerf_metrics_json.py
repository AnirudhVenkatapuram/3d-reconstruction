#!/usr/bin/env python3
"""
Compare two run_nerf_metrics.py JSON outputs (e.g. regular 75% vs quality 75%).

Prints aggregate deltas and per-view deltas joined by image_stem.

Important: PSNR/SSIM/LPIPS are only directly comparable when both models are evaluated
at the same ground-truth resolution (same dataparser downscale). If one run uses
downscale_factor=8 and another uses 4, absolute numbers measure different things —
use this script for aligned per-view trends, and train/eval at a common scale for
a strict "improvement" table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _by_stem(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        stem = r.get("image_stem", "")
        out[stem] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare two NeRF metrics JSON files")
    ap.add_argument("baseline", type=Path, help="JSON from run_nerf_metrics.py (e.g. regular ds8)")
    ap.add_argument("improved", type=Path, help="JSON from run_nerf_metrics.py (e.g. ds4 qlt)")
    ap.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional CSV: per-image deltas (delta = improved - baseline for PSNR/SSIM, neg LPIPS is better)",
    )
    args = ap.parse_args()

    a = _load(args.baseline)
    b = _load(args.improved)

    la = a.get("aggregate", {})
    lb = b.get("aggregate", {})

    print("=== Aggregate (mean ± std) ===")
    print(f"Baseline: {a.get('method_name')}  checkpoint: {Path(str(a.get('checkpoint', ''))).name}")
    print(f"Improved: {b.get('method_name')}  checkpoint: {Path(str(b.get('checkpoint', ''))).name}")
    print(f"Splits:   baseline={a.get('split')}  improved={b.get('split')}")
    print(f"Images:   baseline={a.get('num_images')}  improved={b.get('num_images')}")
    print()

    keys = [("psnr", "dB", True), ("ssim", "", True), ("lpips", "", False)]
    # For LPIPS, lower is better, so positive delta in (improved - baseline) means improvement if negative... we'll print raw delta

    print(f"{'metric':<8} {'baseline':>14} {'improved':>14} {'delta':>10}  (delta = improved - baseline)")
    for name, _unit, _higher_better in keys:
        vb, sb = la.get(name), la.get(f"{name}_std")
        vi, si = lb.get(name), lb.get(f"{name}_std")
        if vb is None or vi is None:
            continue
        d = float(vi) - float(vb)
        bstr = f"{vb:.4f}" if name == "ssim" or name == "lpips" else f"{vb:.3f}"
        istr = f"{vi:.4f}" if name == "ssim" or name == "lpips" else f"{vi:.3f}"
        dstr = f"{d:+.4f}" if name in ("ssim", "lpips") else f"{d:+.3f}"
        note = ""
        if name == "lpips":
            note = "  (negative delta = better)" if d < 0 else "  (positive delta = worse)"
        elif name == "psnr":
            note = "  (positive delta = better)" if d > 0 else ""
        print(f"{name:<8} {bstr:>14} {istr:>14} {dstr:>10}{note}")

    print()
    stems_a = _by_stem(a.get("per_image", []))
    stems_b = _by_stem(b.get("per_image", []))
    common = sorted(set(stems_a.keys()) & set(stems_b.keys()))
    if not common:
        print("No overlapping image_stem between runs — cannot compute per-view deltas.")
        return

    rows_out: List[Tuple[str, float, float, float, float, float, float, float, float, float]] = []
    for stem in common:
        ra, rb = stems_a[stem], stems_b[stem]
        p0, p1 = float(ra["psnr"]), float(rb["psnr"])
        s0, s1 = float(ra["ssim"]), float(rb["ssim"])
        l0, l1 = float(ra["lpips"]), float(rb["lpips"])
        rows_out.append((stem, p0, p1, p1 - p0, s0, s1, s1 - s0, l0, l1, l1 - l0))

    # Sort by PSNR improvement descending
    rows_out.sort(key=lambda x: x[3], reverse=True)

    print(f"=== Per-view deltas ({len(common)} views) — delta = improved - baseline ===")
    print(f"{'stem':<16} {'dPSNR':>8} {'dSSIM':>10} {'dLPIPS':>10}")
    for row in rows_out:
        stem, _p0, _p1, dp, _s0, _s1, ds, _l0, _l1, dl = row
        print(f"{stem:<16} {dp:+8.3f} {ds:+10.4f} {dl:+10.4f}")

    if args.csv:
        import csv

        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "image_stem",
                    "psnr_baseline",
                    "psnr_improved",
                    "d_psnr",
                    "ssim_baseline",
                    "ssim_improved",
                    "d_ssim",
                    "lpips_baseline",
                    "lpips_improved",
                    "d_lpips",
                ]
            )
            for row in rows_out:
                stem, p0, p1, dp, s0, s1, ds, l0, l1, dl = row
                w.writerow([stem, p0, p1, dp, s0, s1, ds, l0, l1, dl])
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
