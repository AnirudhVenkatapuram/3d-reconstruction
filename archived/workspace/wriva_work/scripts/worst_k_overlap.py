#!/usr/bin/env python3
"""
Compare worst-k image stems across metrics JSON files (run_nerf_metrics.py output).

Default metric key: lowest_psnr (first k entries). Prints intersections and writes optional markdown.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def stems_worst(
    data: dict[str, Any],
    metric_key: str,
    k: int,
) -> list[str]:
    wb = data.get("worst_by_metric") or {}
    rows = wb.get(metric_key) or []
    out: list[str] = []
    for r in rows[:k]:
        stem = r.get("image_stem")
        if stem:
            out.append(str(stem))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Worst-k stem overlap across metrics JSON files")
    p.add_argument("json_files", nargs="+", type=Path, help="Paths to metrics JSON")
    p.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Labels for each JSON (default: file stem)",
    )
    p.add_argument("--k", type=int, default=5, help="Top worst views to take from each list")
    p.add_argument(
        "--metric",
        default="lowest_psnr",
        choices=("lowest_psnr", "lowest_ssim", "highest_lpips"),
        help="Which worst_by_metric list to use",
    )
    p.add_argument("--markdown-out", type=Path, default=None, help="Write summary markdown here")
    args = p.parse_args()

    files = args.json_files
    labels = args.labels
    if labels is None:
        labels = [f.stem for f in files]
    elif len(labels) != len(files):
        raise SystemExit("--labels count must match json_files")

    sets: list[tuple[str, set[str], list[str]]] = []
    for label, path in zip(labels, files):
        with path.open() as f:
            data = json.load(f)
        lst = stems_worst(data, args.metric, args.k)
        sets.append((label, set(lst), lst))

    lines: list[str] = []
    lines.append(f"# Worst-{args.k} overlap (`{args.metric}`)\n")
    for label, _s, lst in sets:
        lines.append(f"- **{label}:** `{', '.join(lst)}`\n")

    if len(sets) >= 2:
        lines.append("\n## Pairwise intersections\n\n")
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                a, sa, la = sets[i]
                b, sb, lb = sets[j]
                inter = sorted(sa & sb)
                lines.append(f"- **{a}** ∩ **{b}** ({len(inter)}): `{', '.join(inter) if inter else '∅'}`\n")

    if len(sets) >= 2:
        acc = sets[0][1]
        for _label, s, _lst in sets[1:]:
            acc = acc & s
        lines.append(f"\n## All pipelines ({len(sets)}-way)\n\n")
        lines.append(f"- **Intersection:** `{', '.join(sorted(acc)) if acc else '∅'}`\n")

    text = "".join(lines)
    print(text)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.markdown_out}", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
