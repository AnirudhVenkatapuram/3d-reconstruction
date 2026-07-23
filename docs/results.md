# Results

Factorial benchmark on the WRIVA Johns Hopkins APL building scene. Capture budgets:

| Budget | Meaning |
|--------|---------|
| **100%** | Full contiguous training pool; locked test set (primary reconstruction table) |
| **90%** | ~90% train; interleaved held-out test |
| **75%** | 75% of contiguous train pool (WRIVA-pose capture stress) |

Two independent axes at each budget:

| Axis | Options |
|------|---------|
| **Pose / calibration source** | WRIVA export · COLMAP SfM · VGGT feedforward |
| **View synthesis** | Nerfacto (NeRF) · Splatfacto (3DGS) · FSGR (feature-steered splat) |

VGGT rows use **VGGT-derived poses** exported in a COLMAP-style sparse format for Nerfstudio. They are **not** “COLMAP SfM on top of VGGT” unless a separate classical SfM stage is explicitly run. FSGR uses **WRIVA poses** plus a VGGT **feature cache** (not VGGT poses).

DreamSim in the 100% and 90% tables is **`open_clip_vitb32`** (`dreamsim==0.2.1`).

## Table 1 — 100% full capture

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 16.23 | 0.328 | 0.694 | 0.256 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 23.13 | 0.711 | 0.353 | 0.112 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 16.63 | 0.359 | 0.673 | 0.264 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 22.53 | 0.678 | 0.353 | **0.070** |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.88 | 0.326 | 0.691 | 0.283 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 21.81 | 0.581 | 0.492 | 0.103 |
| 7 | FSGR | WRIVA + VGGT features | FSGR | **25.64** | **0.784** | **0.276** | 0.100 |

Source: [`results/paper_table_7row_100pct.csv`](../results/paper_table_7row_100pct.csv)

## Table 2 — 90% interleaved holdout

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 14.87 | 0.281 | 0.709 | 0.327 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 13.26 | 0.264 | 0.535 | 0.359 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 14.78 | 0.285 | 0.699 | 0.283 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 14.06 | 0.288 | 0.550 | 0.256 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | **15.21** | 0.281 | 0.692 | **0.269** |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 13.47 | 0.243 | 0.621 | 0.342 |
| 7 | FSGR | WRIVA + VGGT features | FSGR | 12.99 | 0.218 | 0.560 | 0.382 |

Source: [`results/paper_table_7row_90pct.csv`](../results/paper_table_7row_90pct.csv)

## Table 3 — 75% capture stress (WRIVA poses)

Same held-out val/test as the locked contiguous protocol; only the training pool shrinks.

| Method | Train budget | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|--------------|--------|--------|---------|
| WRIVA + NeRF | Legacy 100% pool holdout | 15.63 | 0.315 | 0.729 |
| WRIVA + NeRF | **75%** of train pool | 14.44 | 0.295 | 0.737 |
| WRIVA + 3DGS | Legacy 100% pool holdout | 14.12 | 0.324 | 0.556 |
| WRIVA + 3DGS | **75%** of train pool | 13.41 | 0.307 | 0.565 |

Source: [`results/paper_table_75pct_wriva.csv`](../results/paper_table_75pct_wriva.csv)

![Capture stress delta](../assets/figures/locked_v2_03_delta_psnr_capture_stress.png)

Paired per-stem deltas: [`results/paired_splatfacto_100_vs_75_stems.csv`](../results/paired_splatfacto_100_vs_75_stems.csv).

## Key findings

### 1. Full-capture (100%) reconstruction is strong for splat / FSGR

Under the full training pool, FSGR and 3DGS reach ~22–26 dB PSNR and DreamSim ~0.07–0.11. NeRF stays near ~16 dB / DreamSim ~0.26. For **scene reconstruction from the full capture**, renderer choice dominates.

### 2. Interleaved 90% holdout is much harder

PSNR collapses to ~13–15 dB and DreamSim rises to ~0.26–0.38 across methods. Novel-view / missing-frame stress remains significant even with interleaved (easier than contiguous-tail) holdouts.

### 3. Pose quality matters most under holdout, less under 100%

Under 90%, VGGT + NeRF is among the strongest rows; under 100%, COLMAP + 3DGS and FSGR lead. Do not collapse these into one “winner.”

### 4. 75% capture stress (WRIVA poses)

Shrinking the contiguous train pool from 85 → 64 images costs ~1 dB PSNR on WRIVA NeRF/splat under the legacy holdout protocol.

### 5. Shared hard views differ by budget

- **100% (`100pct`):** 5-way worst-5 intersection at **`image_000095`**; NeRF ∩ splat also share 096, 099, 100 — residual `blur` / `floaters` / `dynamic_ghost`. See [`results/worst5_overlap_100pct.md`](../results/worst5_overlap_100pct.md). Panels for **all seven methods**: [`assets/figures/failure_taxonomy/100pct/`](../assets/figures/failure_taxonomy/100pct/).
- **90% (`interleaved`):** hard stems are **`image_000010`, `image_000070`** (5-way), plus 080 / 090 — holdout extrapolation, not the legacy 093–096 set. See [`results/worst5_overlap_interleaved.md`](../results/worst5_overlap_interleaved.md). Panels for **all seven methods**: [`assets/figures/failure_taxonomy/interleaved/`](../assets/figures/failure_taxonomy/interleaved/).
- **Legacy contiguous / 75%:** stems **`image_000093`, `image_000095`, `image_000096`** under the old holdout lock — historical taxonomy rows only.

Qualitative tags and GT|pred panels: [`docs/failure-taxonomy.md`](failure-taxonomy.md) · [`assets/figures/failure_taxonomy/`](../assets/figures/failure_taxonomy/).

![Per-view PSNR heatmap](../assets/figures/locked_v2_04_psnr_heatmap.png)

## Limitations

- **One scene** — outdoor facade; results may not generalize to indoor or multi-altitude captures
- **75% seven-row matrix** — currently WRIVA-pose NeRF/splat only under the legacy contiguous lock (not re-run on `interleaved` companions)
- **Static-scene assumption** — dynamic pedestrians and rigs remain a systematic failure mode
- **Aggregate bars** under `assets/figures/locked_v2_0*.png` may still reflect an older contiguous-holdout aggregate; prefer the CSV tables above for 100%/90% numbers. Taxonomy panels under `assets/figures/failure_taxonomy/` match the reported packs.
