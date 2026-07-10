#!/usr/bin/env python3
"""
Build 2D and 3D presentation figures from protocol-v2 explicit metrics CSVs.

  python plot_locked_v2_figures.py
  python plot_locked_v2_figures.py --out-dir ./my_figs \\
    --pack100 /scratch/USER/.../t02_v01_s00_input_locked_v2_100/metrics_eval_locked_v2_explicit_split

Requires: matplotlib, numpy (no pandas).
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection

from plot_common import setup_style


def read_metrics_csv(path: Path) -> Tuple[List[str], Dict[str, Tuple[float, float, float]]]:
    """Return stem order (sorted) and stem -> (psnr, ssim, lpips)."""
    stems: List[str] = []
    data: Dict[str, Tuple[float, float, float]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            stem = row["image_stem"]
            stems.append(stem)
            data[stem] = (
                float(row["psnr"]),
                float(row["ssim"]),
                float(row["lpips"]),
            )
    stems = sorted(stems, key=lambda s: s)
    return stems, {s: data[s] for s in stems}


def read_paired_psnr_delta(path: Path) -> Tuple[List[str], List[float]]:
    stems, d = [], []
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            stems.append(row["image_stem"])
            d.append(float(row["d_psnr_b_minus_a"]))
    order = sorted(range(len(stems)), key=lambda i: stems[i])
    stems = [stems[i] for i in order]
    d = [d[i] for i in order]
    return stems, d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--pack100",
        type=Path,
        default=None,
        help="Directory with explicit-split CSVs for the 100%%-train pack",
    )
    ap.add_argument(
        "--pack75",
        type=Path,
        default=None,
        help="Directory with explicit-split CSVs for the 75%%-train pack",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write PNGs (default: wriva_work/figures_locked_v2 next to repo scripts)",
    )
    ap.add_argument(
        "--tag",
        type=str,
        default="11586729",
        help="Suffix in filenames like nerfacto_explicit_100pct_TAG.csv",
    )
    ap.add_argument(
        "--paper-matrix",
        action="store_true",
        help="Also emit 7-row Table-1 aggregate bars (100%% capture only)",
    )
    ap.add_argument(
        "--fsgr-tag",
        type=str,
        default="12807846",
        help="Job tag for fsgr_explicit_100pct CSV when using --paper-matrix",
    )
    args = ap.parse_args()

    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "user"
    scratch = Path(f"/scratch/{user}/wriva/wriva_work_exports")
    default100 = scratch / "t02_v01_s00_input_locked_v2_100" / "metrics_eval_locked_v2_explicit_split"
    default75 = scratch / "t02_v01_s00_input_locked_v2_75" / "metrics_eval_locked_v2_explicit_split"
    pack100 = args.pack100 or default100
    pack75 = args.pack75 or default75

    script_dir = Path(__file__).resolve().parent
    out_dir = args.out_dir or (script_dir.parent / "figures_locked_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag

    nf100 = pack100 / f"nerfacto_explicit_100pct_{tag}.csv"
    sf100 = pack100 / f"splatfacto_explicit_100pct_{tag}.csv"
    nf75 = pack75 / f"nerfacto_explicit_75pct_{tag}.csv"
    sf75 = pack75 / f"splatfacto_explicit_75pct_{tag}.csv"
    paired_n = pack100 / f"paired_nerf_100_vs_75_{tag}.csv"
    paired_s = pack100 / f"paired_splat_100_vs_75_{tag}.csv"

    for p in (nf100, sf100, nf75, sf75, paired_n, paired_s):
        if not p.is_file():
            raise SystemExit(f"Missing required file: {p}\nPass --pack100 / --pack75 if your paths differ.")

    setup_style()

    stems_nf, d_nf100 = read_metrics_csv(nf100)
    _, d_sf100 = read_metrics_csv(sf100)
    _, d_nf75 = read_metrics_csv(nf75)
    _, d_sf75 = read_metrics_csv(sf75)

    labels = ["Nerfacto 100%", "Splatfacto 100%", "Nerfacto 75%", "Splatfacto 75%"]
    colors = ["#2a6f97", "#38a3a5", "#9b2226", "#ee9b00"]

    # --- Means for aggregate bars
    def means(d: Dict[str, Tuple[float, float, float]]) -> Tuple[float, float, float]:
        arr = np.array([d[s] for s in stems_nf])
        return float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())

    m_nf100 = means(d_nf100)
    m_sf100 = means(d_sf100)
    m_nf75 = means(d_nf75)
    m_sf75 = means(d_sf75)
    agg = np.array([m_nf100, m_sf100, m_nf75, m_sf75])

    # 1) Grouped aggregate metrics (3 subplots)
    fig1, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    metric_names = ("PSNR ↑", "SSIM ↑", "LPIPS ↓")
    for j, name in enumerate(("psnr", "ssim", "lpips")):
        ax = axes[j]
        idx = j
        bars = ax.bar(labels, agg[:, idx], color=colors, edgecolor="0.2", linewidth=0.8)
        ax.set_title(metric_names[j])
        ax.set_ylabel("PSNR" if j == 0 else ("SSIM" if j == 1 else "LPIPS (lower is better)"))
        ax.tick_params(axis="x", rotation=22)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    fig1.suptitle(
        "Locked v2 — mean test metrics\n(10 views, same test set for all runs)",
        fontsize=12,
    )
    p_agg = out_dir / "locked_v2_01_aggregate_bars.png"
    fig1.savefig(p_agg, bbox_inches="tight", facecolor="white")
    plt.close(fig1)
    print("Wrote", p_agg)

    # 2) PSNR vs test view (line plot)
    x = np.arange(len(stems_nf))
    fig2, ax = plt.subplots(figsize=(11, 4.5))
    series = [
        ([d_nf100[s][0] for s in stems_nf], "Nerfacto 100%"),
        ([d_sf100[s][0] for s in stems_nf], "Splatfacto 100%"),
        ([d_nf75[s][0] for s in stems_nf], "Nerfacto 75%"),
        ([d_sf75[s][0] for s in stems_nf], "Splatfacto 75%"),
    ]
    for (y, lab), c in zip(series, colors):
        ax.plot(x, y, marker="o", linewidth=2, markersize=5, label=lab, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("image_", "") for s in stems_nf], rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Test image (held out from training)")
    ax.set_ylabel("PSNR (higher is better)")
    ax.set_title("Per-view PSNR — same 10 cameras for every curve")
    ax.legend(loc="lower right", ncol=2)
    fig2.tight_layout()
    p_line = out_dir / "locked_v2_02_psnr_lines_by_view.png"
    fig2.savefig(p_line, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print("Wrote", p_line)

    # 3) Capture stress: ΔPSNR (75% − 100%) per view
    st_n, dn = read_paired_psnr_delta(paired_n)
    st_s, ds = read_paired_psnr_delta(paired_s)
    assert st_n == st_s
    fig3, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.36
    x = np.arange(len(st_n))
    ax.bar(x - w / 2, dn, width=w, label="ΔPSNR Nerfacto (75% − 100%)", color="#9b2226", edgecolor="0.2")
    ax.bar(x + w / 2, ds, width=w, label="ΔPSNR Splatfacto (75% − 100%)", color="#ee9b00", edgecolor="0.2")
    ax.axhline(0, color="0.4", linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("image_", "") for s in st_n], rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Test image")
    ax.set_ylabel("ΔPSNR (negative = worse with 75% train)")
    ax.set_title("Capture stress: change in PSNR when dropping 25% of training views")
    ax.legend()
    fig3.tight_layout()
    p_delta = out_dir / "locked_v2_03_delta_psnr_capture_stress.png"
    fig3.savefig(p_delta, bbox_inches="tight", facecolor="white")
    plt.close(fig3)
    print("Wrote", p_delta)

    # 4) Heatmap PSNR (4 rows x 10 cols)
    mat = np.array(
        [
            [d_nf100[s][0] for s in stems_nf],
            [d_sf100[s][0] for s in stems_nf],
            [d_nf75[s][0] for s in stems_nf],
            [d_sf75[s][0] for s in stems_nf],
        ]
    )
    fig4, ax = plt.subplots(figsize=(10.5, 3.8))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Nerfacto 100%", "Splatfacto 100%", "Nerfacto 75%", "Splatfacto 75%"])
    ax.set_xticks(range(len(stems_nf)))
    ax.set_xticklabels([s.replace("image_", "") for s in stems_nf], rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Test image")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("PSNR")
    ax.set_title("PSNR heatmap (brighter = higher PSNR)")
    fig4.tight_layout()
    p_hm = out_dir / "locked_v2_04_psnr_heatmap.png"
    fig4.savefig(p_hm, bbox_inches="tight", facecolor="white")
    plt.close(fig4)
    print("Wrote", p_hm)

    # 5) 3D scatter: each dot = one test view; color = which of 4 runs
    fig5 = plt.figure(figsize=(9.5, 7))
    ax5 = fig5.add_subplot(111, projection="3d")
    for dmap, lab, c in zip(
        (d_nf100, d_sf100, d_nf75, d_sf75),
        labels,
        colors,
    ):
        xs = np.array([dmap[s][0] for s in stems_nf])
        ys = np.array([dmap[s][1] for s in stems_nf])
        zs = np.array([dmap[s][2] for s in stems_nf])
        ax5.scatter(xs, ys, zs, c=c, s=55, alpha=0.85, depthshade=True, label=lab, edgecolors="0.15", linewidths=0.3)
    ax5.set_xlabel("PSNR")
    ax5.set_ylabel("SSIM")
    ax5.set_zlabel("LPIPS")
    ax5.set_title("3D metric space (10 views × 4 training conditions)")
    ax5.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig5.tight_layout()
    p_3d = out_dir / "locked_v2_05_3d_psnr_ssim_lpips_scatter.png"
    fig5.savefig(p_3d, bbox_inches="tight", facecolor="white")
    plt.close(fig5)
    print("Wrote", p_3d)

    # 6) LPIPS vs PSNR bubble (SSIM -> size) — 2D "technical" scatter
    fig6, ax = plt.subplots(figsize=(8.5, 6))
    size_scale = 400.0
    for dmap, lab, c in zip((d_nf100, d_sf100, d_nf75, d_sf75), labels, colors):
        xs = np.array([dmap[s][0] for s in stems_nf])
        ys = np.array([dmap[s][2] for s in stems_nf])
        ss = np.array([dmap[s][1] for s in stems_nf])
        sz = size_scale * (ss - ss.min()) / max(ss.max() - ss.min(), 1e-9) + 25
        ax.scatter(xs, ys, s=sz, c=c, alpha=0.65, label=lab, edgecolors="0.2", linewidths=0.5)
    ax.set_xlabel("PSNR (higher →)")
    ax.set_ylabel("LPIPS (lower is better ↑)")
    ax.set_title("LPIPS vs PSNR (bubble size scales with SSIM within each series)")
    ax.legend()
    fig6.tight_layout()
    p_bub = out_dir / "locked_v2_06_lpips_vs_psnr_bubbles.png"
    fig6.savefig(p_bub, bbox_inches="tight", facecolor="white")
    plt.close(fig6)
    print("Wrote", p_bub)

    if args.paper_matrix:
        _write_paper_matrix_bars(
            pack100,
            out_dir,
            tag=args.tag,
            fsgr_tag=args.fsgr_tag,
        )

    print("\nAll figures written to:", out_dir.resolve())


def _write_paper_matrix_bars(
    pack100: Path,
    out_dir: Path,
    *,
    tag: str,
    fsgr_tag: str,
) -> None:
    """Seven measured rows at 100%% training capture (Table 1)."""
    specs = [
        (f"nerfacto_explicit_100pct_{tag}.csv", "WRIVA+NeRF", "#2a6f97"),
        (f"splatfacto_explicit_100pct_{tag}.csv", "WRIVA+3DGS", "#38a3a5"),
        (f"colmap_nerf_explicit_100pct_{tag}.csv", "COLMAP+NeRF", "#5c4d7d"),
        (f"colmap_splat_explicit_100pct_{tag}.csv", "COLMAP+3DGS", "#7b6b8a"),
        (f"vggt_nerf_explicit_100pct_{tag}.csv", "VGGT+NeRF", "#bc4749"),
        (f"vggt_splat_explicit_100pct_{tag}.csv", "VGGT+3DGS", "#ee9b00"),
        (f"fsgr_explicit_100pct_{fsgr_tag}.csv", "FSGR", "#6a4c93"),
    ]
    labels: List[str] = []
    colors: List[str] = []
    rows_metrics: List[Tuple[float, float, float]] = []
    for fname, lab, col in specs:
        path = pack100 / fname
        if not path.is_file():
            prefix = fname.rsplit("_", 1)[0]  # strip job tag — wrong
            prefix = "_".join(fname.replace(".csv", "").split("_")[:-1])
            alt = sorted(pack100.glob(f"{prefix}_*.csv"))
            path = alt[-1] if alt else path
        if not path.is_file():
            print(f"Skip paper-matrix row (missing CSV): {lab}")
            continue
        stems, d = read_metrics_csv(path)
        arr = np.array([d[s] for s in stems])
        rows_metrics.append((float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())))
        labels.append(lab)
        colors.append(col)

    if len(labels) < 2:
        print("Not enough CSVs for paper-matrix figure — run GPU jobs first.")
        return

    agg = np.array(rows_metrics)
    fig, axes = plt.subplots(1, 3, figsize=(max(12, len(labels) * 1.4), 4.5), layout="constrained")
    metric_names = ("PSNR ↑", "SSIM ↑", "LPIPS ↓")
    for j in range(3):
        ax = axes[j]
        bars = ax.bar(labels, agg[:, j], color=colors, edgecolor="0.2", linewidth=0.8)
        ax.set_title(metric_names[j])
        ax.tick_params(axis="x", rotation=28)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    fig.suptitle("Paper Table 1 — 7-row factorial (100% train, same 10 test views)", fontsize=12)
    p_out = out_dir / "paper_table_7row_aggregate_bars.png"
    fig.savefig(p_out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", p_out)


if __name__ == "__main__":
    main()
