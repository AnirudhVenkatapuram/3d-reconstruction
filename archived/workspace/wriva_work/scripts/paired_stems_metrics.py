#!/usr/bin/env python3
"""
Pair per-image metrics from two run_nerf_metrics.py JSON files on the intersection
of image_stem. Use when comparing different capture bundles or checkpoints.

Example:
  python paired_stems_metrics.py metrics_a.json metrics_b.json --label-a 100pct --label-b 75pct
  python paired_stems_metrics.py a.json b.json --csv-out paired_delta.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def load_per_image(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open() as f:
        data = json.load(f)
    rows = data.get("per_image") or []
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        stem = r.get("image_stem")
        if stem:
            out[str(stem)] = r
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Paired metrics on common image_stem across two JSON files")
    p.add_argument("json_a", type=Path, help="First metrics JSON (e.g. 100% bundle)")
    p.add_argument("json_b", type=Path, help="Second metrics JSON (e.g. 75% bundle)")
    p.add_argument("--label-a", default="A", help="Column label for first JSON")
    p.add_argument("--label-b", default="B", help="Column label for second JSON")
    p.add_argument("--csv-out", type=Path, default=None, help="Optional CSV path for paired rows + deltas")
    args = p.parse_args()

    ma = load_per_image(args.json_a)
    mb = load_per_image(args.json_b)
    common = sorted(set(ma.keys()) & set(mb.keys()))

    print(f"Stems only in {args.label_a}: {len(set(ma) - set(mb))}")
    print(f"Stems only in {args.label_b}: {len(set(mb) - set(ma))}")
    print(f"Intersection (paired): {len(common)}")
    if not common:
        print("No common stems — cannot pair per-view metrics.")
        return

    lines: List[List[str]] = []
    header = [
        "image_stem",
        f"psnr_{args.label_a}",
        f"psnr_{args.label_b}",
        "d_psnr_b_minus_a",
        f"ssim_{args.label_a}",
        f"ssim_{args.label_b}",
        "d_ssim_b_minus_a",
        f"lpips_{args.label_a}",
        f"lpips_{args.label_b}",
        "d_lpips_b_minus_a",
    ]
    lines.append(header)

    for stem in common:
        a, b = ma[stem], mb[stem]
        pa, pb = float(a["psnr"]), float(b["psnr"])
        sa, sb = float(a["ssim"]), float(b["ssim"])
        la, lb = float(a["lpips"]), float(b["lpips"])
        row = [
            stem,
            f"{pa:.6f}",
            f"{pb:.6f}",
            f"{pb - pa:.6f}",
            f"{sa:.6f}",
            f"{sb:.6f}",
            f"{sb - sa:.6f}",
            f"{la:.6f}",
            f"{lb:.6f}",
            f"{lb - la:.6f}",
        ]
        lines.append(row)

    for row in lines:
        print(",".join(row))

    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="") as f:
            csv.writer(f).writerows(lines)
        print(f"Wrote {args.csv_out}", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
