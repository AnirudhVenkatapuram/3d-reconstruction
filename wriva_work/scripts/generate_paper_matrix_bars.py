#!/usr/bin/env python3
"""Generate nested-budget (and optional topology) aggregate bar charts."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_common import setup_style

COLORS = {
    "WRIVA + NeRF": "#2a6f97",
    "WRIVA + 3DGS": "#38a3a5",
    "COLMAP + NeRF": "#5c4d7d",
    "COLMAP + 3DGS": "#7b6b8a",
    "VGGT + NeRF": "#bc4749",
    "VGGT + 3DGS": "#ee9b00",
    "FSGR": "#6a4c93",
    "FSGR (appendix)": "#6a4c93",
}

METRICS = (
    ("psnr", "PSNR ↑", "{:.2f}"),
    ("ssim", "SSIM ↑", "{:.3f}"),
    ("lpips", "LPIPS ↓", "{:.3f}"),
    ("dreamsim", "DreamSim ↓", "{:.3f}"),
)


def load_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Skip empty metric rows (jobs not finished yet)
    out = []
    for r in rows:
        if not r.get("psnr"):
            continue
        out.append(r)
    return out


def plot_table(rows, title: str, out_path: Path) -> None:
    if not rows:
        print(f"SKIP {out_path.name}: no rows with metrics yet")
        return
    labels = [r["method"] for r in rows]
    colors = [COLORS.get(m, "#444444") for m in labels]
    setup_style()
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.6))
    for ax, (key, ylab, fmt) in zip(axes, METRICS):
        vals = [float(r[key]) for r in rows]
        bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor="0.2", width=0.72)
        ax.set_title(ylab)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=32, ha="right")
        ax.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=2, fontsize=7)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "assets" / "figures",
    )
    ap.add_argument(
        "--include-legacy-topology",
        action="store_true",
        help="Also plot legacy paper_table_7row_100pct/90pct CSVs as topology charts",
    )
    args = ap.parse_args()

    specs = [
        (
            "paper_table_nested_100pct.csv",
            "Nested 100% train — locked val/test",
            "paper_table_nested_100pct_aggregate_bars.png",
        ),
        (
            "paper_table_nested_90pct.csv",
            "Nested 90% train — same locked val/test",
            "paper_table_nested_90pct_aggregate_bars.png",
        ),
        (
            "paper_table_nested_75pct.csv",
            "Nested 75% train — same locked val/test",
            "paper_table_nested_75pct_aggregate_bars.png",
        ),
    ]
    if args.include_legacy_topology:
        specs.extend(
            [
                (
                    "paper_table_7row_100pct.csv",
                    "Topology: contiguous (legacy)",
                    "paper_table_100pct_aggregate_bars.png",
                ),
                (
                    "paper_table_7row_90pct.csv",
                    "Topology ablation: interleaved (legacy mislabeled 90%)",
                    "paper_table_90pct_aggregate_bars.png",
                ),
            ]
        )

    for csv_name, title, out_name in specs:
        csv_path = args.results_dir / csv_name
        if not csv_path.is_file():
            print(f"SKIP missing {csv_path}")
            continue
        plot_table(load_rows(csv_path), title, args.out_dir / out_name)


if __name__ == "__main__":
    main()
