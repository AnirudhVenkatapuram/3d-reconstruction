#!/usr/bin/env python3
"""Generate paper_table_7row_aggregate_bars.png from metrics CSVs (Python 3.6+)."""
import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_common import setup_style


def read_csv(path):
    data = {}
    with open(str(path), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data[row["image_stem"]] = (
                float(row["psnr"]),
                float(row["ssim"]),
                float(row["lpips"]),
            )
    return data


def main():
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "user"
    pack = Path("/scratch/{}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100/metrics_eval_locked_v2_explicit_split".format(user))
    out_dir = Path(__file__).resolve().parent.parent / "figures_locked_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("nerfacto_explicit_100pct_11586729.csv", "WRIVA+NeRF", "#2a6f97"),
        ("splatfacto_explicit_100pct_11586729.csv", "WRIVA+3DGS", "#38a3a5"),
        ("colmap_nerf_explicit_100pct_*.csv", "COLMAP+NeRF", "#5c4d7d"),
        ("colmap_splat_explicit_100pct_*.csv", "COLMAP+3DGS", "#7b6b8a"),
        ("vggt_nerf_explicit_100pct_*.csv", "VGGT+NeRF", "#bc4749"),
        ("vggt_splat_explicit_100pct_*.csv", "VGGT+3DGS", "#ee9b00"),
        ("fsgr_explicit_100pct_12807846.csv", "FSGR", "#6a4c93"),
    ]
    labels, colors, rows = [], [], []
    for pattern, lab, col in specs:
        if "*" in pattern:
            matches = sorted(pack.glob(pattern))
            path = matches[-1] if matches else pack / pattern
        else:
            path = pack / pattern
        if not path.is_file():
            print("Skip (missing):", lab)
            continue
        d = read_csv(path)
        arr = np.array(list(d.values()))
        rows.append((arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean()))
        labels.append(lab)
        colors.append(col)

    setup_style()
    agg = np.array(rows)
    fig, axes = plt.subplots(1, 3, figsize=(max(12, len(labels) * 1.4), 4.5))
    names = ("PSNR", "SSIM", "LPIPS")
    for j, ax in enumerate(axes):
        bars = ax.bar(labels, agg[:, j], color=colors, edgecolor="0.2")
        ax.set_title(names[j])
        ax.tick_params(axis="x", rotation=28)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    fig.suptitle("Paper Table 1 — measured rows (100% train)", fontsize=12)
    fig.tight_layout()
    out = out_dir / "paper_table_7row_aggregate_bars.png"
    fig.savefig(str(out), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    main()
