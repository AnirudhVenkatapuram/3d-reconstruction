# Results

Factorial benchmark on WRIVA Johns Hopkins APL building scene. **100% training capture**, locked 10-view test set (`image_000091`–`image_000100`).

Two independent axes:

| Axis | Options |
|------|---------|
| **Pose / calibration source** | WRIVA export · COLMAP SfM (train-only) · VGGT feedforward |
| **View synthesis** | Nerfacto (NeRF) · Splatfacto (3DGS) · FSGR (feature-steered splat) |

VGGT rows use **VGGT-derived poses** exported in a COLMAP-style sparse format for Nerfstudio. They are **not** “COLMAP SfM on top of VGGT” unless a separate classical SfM stage is explicitly run. FSGR uses **WRIVA poses** plus a VGGT **feature cache** (not VGGT poses).

## Table 1 — pose × renderer (100% train)

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Status |
|-----|--------|------|----------|--------|--------|---------|------------|--------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | **15.63** ± 1.91 | 0.315 | 0.729 | 0.346 ± 0.096 (4/10) | DreamSim partial |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 14.12 ± 3.39 | 0.324 | **0.556** | 0.467 ± 0.246 (7/10) | DreamSim partial |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 11.45 ± 1.94 | 0.271 | 0.866 | 0.674 ± 0.169 (9/10) | measured |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 11.04 ± 1.19 | 0.213 | 0.791 | 0.683 ± 0.128 (9/10) | measured |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.57 ± 1.57 | **0.333** | 0.692 | **0.335** ± 0.141 | measured |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 14.21 ± 2.25 | 0.294 | 0.614 | 0.378 ± 0.166 | measured |
| 7 | FSGR | WRIVA + VGGT features | FSGR | 12.66 ± 2.70 | 0.293 | 0.649 | 0.560 ± 0.188 | measured |

Source: [`results/paper_table_7row.csv`](../results/paper_table_7row.csv)

DreamSim is scored separately (`dreamsim` package, default ensemble). Lower is better. Rows 1–2 still have partial DreamSim coverage until GT/pred pair re-renders finish; PSNR/SSIM/LPIPS for those rows are on the full 10-view set.

![Aggregate metrics](../assets/figures/locked_v2_01_aggregate_bars.png)

## Key findings

### 1. NeRF favors PSNR; 3DGS favors LPIPS (rows 1–2)

Under identical WRIVA poses, Nerfacto achieves higher mean PSNR (+1.5 dB) while Splatfacto achieves lower LPIPS (−0.17). Neither metric alone captures perceptual quality on this scene — see [failure taxonomy](failure-taxonomy.md).

![PSNR vs LPIPS tradeoff](../assets/figures/locked_v2_06_lpips_vs_psnr_bubbles.png)

### 2. Pose quality dominates renderer choice (rows 1–6)

COLMAP train-only SfM drops ~4 dB PSNR vs WRIVA export for both Nerfacto and Splatfacto. VGGT feedforward poses track WRIVA export closely on this scene (rows 5–6 ≈ rows 1–2). SfM drift on outdoor facades is the primary bottleneck for the COLMAP rows, not the choice between NeRF and splatting.

**COLMAP caveat:** 9/10 test views evaluated (`image_000092` failed registration). Training used 81/85 train views.

### 3. DreamSim aligns with the pose story

Best DreamSim (~0.33–0.38) sits with WRIVA/VGGT pose rows. COLMAP rows (~0.67–0.68) land in a failure-like band. Absolute DreamSim values are not directly comparable to the WRIVA/ULTRRA challenge baseline without matching their OpenCLIP single-branch scorer.

### 4. Shared hard views across all methods

Stems **`image_000093`, `image_000095`, `image_000096`** appear in the worst-5 PSNR list for all four WRIVA-pose runs (NeRF and splat, 100% and 75%). These views concentrate scene difficulty — wide fields, dynamic content, specular glass — independent of pipeline choice.

![Per-view PSNR heatmap](../assets/figures/locked_v2_04_psnr_heatmap.png)

### 5. FSGR does not improve baseline splat (row 7)

Feature-steered refinement underperforms WRIVA + Splatfacto on aggregate PSNR and LPIPS. Worth reporting honestly; VGGT feature guidance alone does not fix pose or coverage limits.

## Capture stress (100% vs 75% train)

Same val/test splits; only the training pool shrinks from 85 → 64 images.

![Capture stress delta](../assets/figures/locked_v2_03_delta_psnr_capture_stress.png)

Paired per-stem deltas on all 10 test views: [`results/paired_splatfacto_100_vs_75_stems.csv`](../results/paired_splatfacto_100_vs_75_stems.csv).

## Per-view analysis

![Per-view PSNR lines](../assets/figures/locked_v2_02_psnr_lines_by_view.png)

![Metric tradeoff space](../assets/figures/locked_v2_05_3d_psnr_ssim_lpips_scatter.png)

## Limitations

- **One scene** — outdoor facade; results may not generalize to indoor or multi-altitude captures
- **DreamSim partial on rows 1–2** — finish pair re-renders before treating those DreamSim means as final
- **COLMAP coverage** — 9/10 test views; dropped stems documented in exported `transforms.json`
- **Static-scene assumption** — dynamic pedestrians and rigs are a systematic failure mode
- **Sorted contiguous-tail test set** — harder than interleaved holdouts common in object-centric NVS papers; treat cross-paper absolute PSNR carefully
