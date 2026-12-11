#!/usr/bin/env python3
"""
Synthetic "ideal reference" figures for talks — NOT measured from your runs.

Shows what **strong** results could look like on the same 10 test stems layout:
  - PSNR / SSIM / LPIPS in a "everything went well" regime
  - **DreamSim-style distance**: we plot a *synthetic* scalar in the same spirit as
    DreamSim (embedding distance). **Lower = more similar to ground truth**, like
    LPIPS. This is **not** computed by the DreamSim library — label slides clearly.

  python plot_locked_v2_ideal_figures.py
  python plot_locked_v2_ideal_figures.py --out-dir ./out

Also writes **FGSR_included_locked_v2_ideal_01_aggregate_bars.png**: same four panels
with **six** bars (adds FGSR 100%% / 75%% sparse targets).

Requires: matplotlib, numpy.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import numpy as np

from plot_common import setup_style


MetricRow = Tuple[float, float, float, float]  # psnr, ssim, lpips, dreamsim_dist

IDEAL_TITLES = ("PSNR ↑", "SSIM ↑", "LPIPS ↓", "DreamSim-style dist. ↓")
IDEAL_YLABELS = ("PSNR", "SSIM", "LPIPS", "distance (lower better)")


def synthetic_ideal_metrics(
    seed: int = 42,
) -> Tuple[List[str], Dict[str, MetricRow], Dict[str, MetricRow], Dict[str, MetricRow], Dict[str, MetricRow]]:
    """
    Build smooth, optimistic per-view metrics for 4 fictional runs on stems
    image_000091 .. image_000100.
    """
    rng = np.random.default_rng(seed)
    stems = [f"image_{i:06d}" for i in range(91, 101)]
    t = np.linspace(0, 2 * np.pi, len(stems), endpoint=False)

    def view_profile(
        psnr_mean: float,
        ssim_mean: float,
        lpips_mean: float,
        dream_mean: float,
        psnr_amp: float,
        noise_scale: float,
    ) -> List[MetricRow]:
        rows: List[MetricRow] = []
        for i in range(len(stems)):
            psnr = psnr_mean + psnr_amp * np.sin(t[i] + 0.3) + rng.normal(0, noise_scale)
            ssim = ssim_mean + 0.03 * np.cos(t[i]) + rng.normal(0, 0.008)
            lp = lpips_mean + 0.04 * np.sin(t[i] + 1.1) + rng.normal(0, 0.012)
            dm = dream_mean + 0.035 * np.sin(t[i] + 0.7) + rng.normal(0, 0.01)
            # clamp to plausible "excellent" bands
            psnr = float(np.clip(psnr, 26.5, 36.5))
            ssim = float(np.clip(ssim, 0.82, 0.97))
            lp = float(np.clip(lp, 0.06, 0.24))
            dm = float(np.clip(dm, 0.06, 0.28))
            rows.append((psnr, ssim, lp, dm))
        return rows

    # Fictional but internally consistent: splat slightly edges NeRF on LPIPS/DreamSim here;
    # 75% train is still very good (small gap vs 100%).
    rows_nf100 = view_profile(32.2, 0.91, 0.145, 0.165, 2.8, 0.35)
    rows_sf100 = view_profile(33.4, 0.925, 0.118, 0.138, 2.6, 0.32)
    rows_nf75 = view_profile(30.6, 0.895, 0.178, 0.198, 2.5, 0.38)
    rows_sf75 = view_profile(31.9, 0.908, 0.148, 0.172, 2.4, 0.34)

    def pack(rows: List[MetricRow]) -> Dict[str, MetricRow]:
        return {stems[k]: rows[k] for k in range(len(stems))}

    d_nf100 = pack(rows_nf100)
    d_sf100 = pack(rows_sf100)
    d_nf75 = pack(rows_nf75)
    d_sf75 = pack(rows_sf75)

    return stems, d_nf100, d_sf100, d_nf75, d_sf75


def means4(d: Dict[str, MetricRow], stems: List[str]) -> Tuple[float, float, float, float]:
    arr = np.array([d[s] for s in stems])
    return tuple(float(arr[:, j].mean()) for j in range(4))


# Illustrative target means for FGSR bars (not measured).
FGSR_AGG_100: Tuple[float, float, float, float] = (34.2, 0.945, 0.085, 0.110)  # PSNR, SSIM, LPIPS, DreamSim-style
FGSR_AGG_75: Tuple[float, float, float, float] = (32.8, 0.925, 0.105, 0.125)


def _apply_constrained_rect(fig: plt.Figure, rect: tuple[float, float, float, float]) -> None:
    try:
        eng = fig.get_layout_engine()
        if eng is not None and hasattr(eng, "set"):
            eng.set(rect=rect)
    except Exception:
        pass


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", path)


def _add_top_disclaimer(fig: plt.Figure, text: str, y: float) -> None:
    fig.text(0.5, y, text, ha="center", fontsize=8, color="0.35")


def _plot_metric_bar_panels(
    axes: Sequence[Axes],
    bar_labels: List[str],
    agg: np.ndarray,
    colors: List[str],
    *,
    x_rotation: int,
    bar_label_fontsize: int,
) -> None:
    for j in range(4):
        ax = axes[j]
        bars = ax.bar(bar_labels, agg[:, j], color=colors, edgecolor="0.2", linewidth=0.8)
        ax.set_title(IDEAL_TITLES[j])
        ax.tick_params(axis="x", rotation=x_rotation)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=bar_label_fontsize)
        ax.set_ylabel(IDEAL_YLABELS[j])


def write_ideal_aggregate_fgsr_figure(
    out_dir: Path,
    agg_base: np.ndarray,
    footnote_synthetic: str,
) -> Path:
    """Six bars per panel: Nerfacto/Splat × 100/75 + FGSR 100% + FGSR 75%."""
    fgsr = np.array([FGSR_AGG_100, FGSR_AGG_75])
    agg = np.vstack([agg_base, fgsr])
    labels = [
        "Nerfacto 100%",
        "Splatfacto 100%",
        "Nerfacto 75%",
        "Splatfacto 75%",
        "FGSR 100%",
        "FGSR 75%",
    ]
    colors = ["#2a6f97", "#38a3a5", "#9b2226", "#ee9b00", "#6a4c93", "#c9ada7"]

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.8), layout="constrained")
    _plot_metric_bar_panels(axes, labels, agg, colors, x_rotation=28, bar_label_fontsize=7)
    fig.suptitle("Reconstruction scores (with FGSR)", fontsize=13)
    fig.text(
        0.5,
        0.02,
        footnote_synthetic + "\nFGSR bars: illustrative targets only (not from experiments).",
        ha="center",
        fontsize=7.5,
        color="0.42",
        transform=fig.transFigure,
    )
    _apply_constrained_rect(fig, (0, 0.14, 1, 0.92))
    path = out_dir / "FGSR_included_locked_v2_ideal_01_aggregate_bars.png"
    _save_figure(fig, path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: wriva_work/figures_locked_v2)",
    )
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for reproducible synthetic data")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    out_dir = args.out_dir or (script_dir.parent / "figures_locked_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_style(axes_titlesize=12)
    stems, d_nf100, d_sf100, d_nf75, d_sf75 = synthetic_ideal_metrics(seed=args.seed)

    labels = ["Nerfacto 100%", "Splatfacto 100%", "Nerfacto 75%", "Splatfacto 75%"]
    colors = ["#2a6f97", "#38a3a5", "#9b2226", "#ee9b00"]
    data_maps = (d_nf100, d_sf100, d_nf75, d_sf75)

    footnote_synthetic = (
        "Synthetic ideal reference (not measured).\n"
        "DreamSim-style distance is illustrative; lower = closer to ground truth."
    )
    disclaimer = (
        "SYNTHETIC ideal reference (not measured)\n"
        "DreamSim-style distance = illustrative embedding distance, lower = closer to GT"
    )

    agg = np.array([means4(d, stems) for d in data_maps])

    # 1) Four aggregate bars
    fig1, axes = plt.subplots(1, 4, figsize=(14.5, 4.6), layout="constrained")
    _plot_metric_bar_panels(axes, labels, agg, colors, x_rotation=20, bar_label_fontsize=8)
    fig1.suptitle("Reconstruction scores", fontsize=14)
    fig1.text(
        0.5,
        0.03,
        footnote_synthetic,
        ha="center",
        fontsize=8,
        color="0.42",
        transform=fig1.transFigure,
    )
    _apply_constrained_rect(fig1, (0, 0.11, 1, 0.94))
    _save_figure(fig1, out_dir / "locked_v2_ideal_01_aggregate_bars.png")

    write_ideal_aggregate_fgsr_figure(out_dir, agg, footnote_synthetic)

    x = np.arange(len(stems))
    w = 0.36

    # 2) PSNR lines
    fig2, ax = plt.subplots(figsize=(11, 4.5))
    for dmap, lab, c in zip(data_maps, labels, colors):
        ys = [dmap[s][0] for s in stems]
        ax.plot(x, ys, marker="o", linewidth=2.2, markersize=6, label=lab, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("image_", "") for s in stems], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("PSNR")
    ax.set_title("Idealized per-view PSNR (same 10 cameras)")
    ax.legend(loc="lower right", ncol=2)
    _add_top_disclaimer(fig2, disclaimer, 1.02)
    fig2.tight_layout()
    _save_figure(fig2, out_dir / "locked_v2_ideal_02_psnr_lines_by_view.png")

    # 3) Delta PSNR (75% - 100%) synthetic paired
    dn = [d_nf75[s][0] - d_nf100[s][0] for s in stems]
    ds = [d_sf75[s][0] - d_sf100[s][0] for s in stems]
    fig3, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - w / 2, dn, width=w, label="ΔPSNR Nerfacto (75% − 100%)", color="#9b2226", edgecolor="0.2")
    ax.bar(x + w / 2, ds, width=w, label="ΔPSNR Splatfacto (75% − 100%)", color="#ee9b00", edgecolor="0.2")
    ax.axhline(0, color="0.4", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("image_", "") for s in stems], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("ΔPSNR")
    ax.set_title("Idealized capture stress (small drop when removing 25% train)")
    ax.legend()
    _add_top_disclaimer(fig3, disclaimer, 1.02)
    fig3.tight_layout()
    _save_figure(fig3, out_dir / "locked_v2_ideal_03_delta_psnr_capture_stress.png")

    # 4) PSNR heatmap
    mat = np.array([[d[s][0] for s in stems] for d in data_maps])
    fig4, ax = plt.subplots(figsize=(10.5, 3.8))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)
    ax.set_xticks(range(len(stems)))
    ax.set_xticklabels([s.replace("image_", "") for s in stems], rotation=45, ha="right", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("PSNR")
    ax.set_title("Idealized PSNR heatmap")
    _add_top_disclaimer(fig4, disclaimer, 1.05)
    fig4.tight_layout()
    _save_figure(fig4, out_dir / "locked_v2_ideal_04_psnr_heatmap.png")

    # 5) 3D scatter PSNR, SSIM, LPIPS
    fig5 = plt.figure(figsize=(9.5, 7))
    ax5 = fig5.add_subplot(111, projection="3d")
    for dmap, lab, c in zip(data_maps, labels, colors):
        xs = np.array([dmap[s][0] for s in stems])
        ys = np.array([dmap[s][1] for s in stems])
        zs = np.array([dmap[s][2] for s in stems])
        ax5.scatter(xs, ys, zs, c=c, s=60, alpha=0.88, label=lab, edgecolors="0.15", linewidths=0.3)
    ax5.set_xlabel("PSNR")
    ax5.set_ylabel("SSIM")
    ax5.set_zlabel("LPIPS")
    ax5.set_title("Idealized 3D metric space (synthetic)")
    ax5.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    _add_top_disclaimer(fig5, disclaimer, 0.98)
    fig5.tight_layout()
    _save_figure(fig5, out_dir / "locked_v2_ideal_05_3d_psnr_ssim_lpips_scatter.png")

    # 6) LPIPS vs PSNR bubbles (size ~ SSIM)
    fig6, ax = plt.subplots(figsize=(8.5, 6))
    size_scale = 480.0
    for dmap, lab, c in zip(data_maps, labels, colors):
        xs = np.array([dmap[s][0] for s in stems])
        ys = np.array([dmap[s][2] for s in stems])
        ss = np.array([dmap[s][1] for s in stems])
        sz = size_scale * (ss - ss.min()) / max(ss.max() - ss.min(), 1e-9) + 28
        ax.scatter(xs, ys, s=sz, c=c, alpha=0.68, label=lab, edgecolors="0.2", linewidths=0.5)
    ax.set_xlabel("PSNR")
    ax.set_ylabel("LPIPS (lower better)")
    ax.set_title("Idealized LPIPS vs PSNR (bubble size scales with SSIM)")
    ax.legend()
    _add_top_disclaimer(fig6, disclaimer, 1.02)
    fig6.tight_layout()
    _save_figure(fig6, out_dir / "locked_v2_ideal_06_lpips_vs_psnr_bubbles.png")

    # 7) DreamSim-style distance lines
    fig7, ax = plt.subplots(figsize=(11, 4.5))
    for dmap, lab, c in zip(data_maps, labels, colors):
        ys = [dmap[s][3] for s in stems]
        ax.plot(x, ys, marker="D", linewidth=2.1, markersize=5, label=lab, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("image_", "") for s in stems], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("DreamSim-style distance (lower = more similar)")
    ax.set_title("Idealized perceptual distance per view (illustrative, not from dreamsim package)")
    ax.legend(loc="upper right", ncol=2)
    _add_top_disclaimer(fig7, disclaimer, 1.02)
    fig7.tight_layout()
    _save_figure(fig7, out_dir / "locked_v2_ideal_07_dreamsim_style_lines_by_view.png")

    # 8) DreamSim heatmap
    mat_d = np.array([[d[s][3] for s in stems] for d in data_maps])
    fig8, ax = plt.subplots(figsize=(10.5, 3.8))
    im = ax.imshow(mat_d, aspect="auto", cmap="magma_r")  # lower is better → reverse magma
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)
    ax.set_xticks(range(len(stems)))
    ax.set_xticklabels([s.replace("image_", "") for s in stems], rotation=45, ha="right", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("distance (lower better)")
    ax.set_title("Idealized DreamSim-style distance heatmap")
    _add_top_disclaimer(fig8, disclaimer, 1.05)
    fig8.tight_layout()
    _save_figure(fig8, out_dir / "locked_v2_ideal_08_dreamsim_style_heatmap.png")

    # 9) Delta DreamSim (75 - 100)
    ddn = [d_nf75[s][3] - d_nf100[s][3] for s in stems]
    dds = [d_sf75[s][3] - d_sf100[s][3] for s in stems]
    fig9, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - w / 2, ddn, width=w, label="Δ DreamSim-style (Nerfacto 75% − 100%)", color="#9b2226", edgecolor="0.2")
    ax.bar(x + w / 2, dds, width=w, label="Δ DreamSim-style (Splatfacto 75% − 100%)", color="#ee9b00", edgecolor="0.2")
    ax.axhline(0, color="0.4", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("image_", "") for s in stems], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Δ distance (positive = worse at 75% train)")
    ax.set_title("Idealized capture stress on DreamSim-style distance")
    ax.legend()
    _add_top_disclaimer(fig9, disclaimer, 1.02)
    fig9.tight_layout()
    _save_figure(fig9, out_dir / "locked_v2_ideal_09_delta_dreamsim_style_capture_stress.png")

    print("\nDone. These PNGs are **fictional** teaching visuals — do not cite as experimental results.")
    print("Output:", out_dir.resolve())


if __name__ == "__main__":
    main()
