# WRIVA View Synthesis Benchmark

Factorial evaluation of **pose sources** × **view synthesizers** on real outdoor imagery from the [WRIVA Public Dataset](https://ieee-dataport.org/open-access/wriva-public-data) (DOI [10.21227/cjk5-gf33](https://doi.org/10.21227/cjk5-gf33)).

**Scene:** Johns Hopkins University Applied Physics Laboratory building (outdoor facade)  
**Goal:** Document *where and why* each pipeline fails — not who wins a leaderboard.

![Aggregate metrics on locked 10-view test set](assets/figures/locked_v2_01_aggregate_bars.png)

---

## The problem

Early comparisons mixed two independent axes:

| Axis | Options |
|------|---------|
| **Pose source** | WRIVA export · COLMAP SfM · VGGT feedforward |
| **View synthesis** | Nerfacto (NeRF) · Splatfacto (3DGS) · FSGR |

Comparing "WRIVA poses + NeRF" against "VGGT bundle + COLMAP + 3DGS" confounds pose error with renderer choice. This benchmark **separates** them with a **locked evaluation protocol**: the same scored views and the same seven method rows at each capture budget.

```mermaid
flowchart TB
  subgraph data [Data prep]
    WRIVA[WRIVA IEEE DataPort] --> Export[export_nerfstudio.py]
    Export --> Splits[Capture budgets 100 / 90 / 75]
  end
  subgraph poses [Pose sources]
    Splits --> P1[WRIVA export]
    Splits --> P2[COLMAP SfM]
    Splits --> P3[VGGT feedforward]
  end
  subgraph render [View synthesis]
    P1 --> R1[Nerfacto]
    P1 --> R2[Splatfacto]
    P1 --> R7[FSGR]
    P2 --> R3[Nerfacto]
    P2 --> R4[Splatfacto]
    P3 --> R5[Nerfacto]
    P3 --> R6[Splatfacto]
  end
  render --> Eval[PSNR / SSIM / LPIPS / DreamSim]
  Eval --> Tax[Failure taxonomy]
```

---

## Capture budgets (100% / 90% / 75%)

This work grades **3D scene reconstruction** under different amounts of training capture:

| Budget | Train policy | What is scored | Role |
|--------|--------------|----------------|------|
| **100%** | Full contiguous training pool; val/test held out | Locked test views | Primary full-capture table |
| **90%** | ~90% of images for training; ~10% **interleaved** held-out test (every ~Nth frame) | Novel-view check without training on those stems | Holdout ablation |
| **75%** | 75% of the training pool; same held-out val/test as the locked contiguous protocol | Capture-stress ablation | Lower budget |

DreamSim for the **100%** and **90%** tables below uses **`open_clip_vitb32`** (`dreamsim==0.2.1`), matching the WRIVA/ULTRRA scoring protocol.

**Terminology:** WRIVA / COLMAP / VGGT are **pose sources**. Nerfacto / Splatfacto / FSGR are **view-synthesis methods**. VGGT rows export feedforward poses in a COLMAP-style format for Nerfstudio; they do **not** mean classical COLMAP SfM is run on top of VGGT. FSGR keeps **WRIVA poses** and uses VGGT only as a **feature** prior.

---

## Results — 100% (full capture)

Primary table: each method trains on the full contiguous training pool and is scored on the locked test set.

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 16.23 | 0.328 | 0.694 | 0.256 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 23.13 | 0.711 | 0.353 | 0.112 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 16.63 | 0.359 | 0.673 | 0.264 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 22.53 | 0.678 | 0.353 | **0.070** |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.88 | 0.326 | 0.691 | 0.283 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 21.81 | 0.581 | 0.492 | 0.103 |
| 7 | FSGR | WRIVA + VGGT features | FSGR | **25.64** | **0.784** | **0.276** | 0.100 |

CSV: [results/paper_table_7row_100pct.csv](results/paper_table_7row_100pct.csv) · Analysis: [docs/results.md](docs/results.md)

### Key findings (100%)

1. **With full capture, 3DGS and FSGR reconstruct the scene far better than NeRF on this facade** — FSGR leads PSNR/SSIM/LPIPS; COLMAP + 3DGS leads DreamSim.
2. **Pose source matters less under the full training pool** — COLMAP and WRIVA splat rows are close; NeRF rows stay in a lower band (~16 dB / DreamSim ~0.26).
3. **100% answers “can we build a usable 3D visual from this capture?”** — Use **90%** for a stricter novel-view / missing-frame check.

---

## Results — 90% (~90% train; interleaved holdout)

~10% of frames held out in an **interleaved** pattern (every ~Nth sorted stem → test). Those stems are **not** in `train_filenames`. Same seven methods.

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 14.87 | 0.281 | 0.709 | 0.327 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 13.26 | 0.264 | 0.535 | 0.359 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 14.78 | 0.285 | 0.699 | 0.283 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 14.06 | 0.288 | 0.550 | 0.256 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | **15.21** | 0.281 | 0.692 | **0.269** |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 13.47 | 0.243 | 0.621 | 0.342 |
| 7 | FSGR | WRIVA + VGGT features | FSGR | 12.99 | 0.218 | 0.560 | 0.382 |

CSV: [results/paper_table_7row_90pct.csv](results/paper_table_7row_90pct.csv)

Interleaved holdout is much harder than 100% full-capture scoring: PSNR stays ~13–15 dB and DreamSim rises into the ~0.26–0.38 band. This is the novel-view / missing-frame stress test.

---

## Results — 75% (capture stress)

Existing locked protocol: train on **75% of the training pool** only; val/test stems match the locked contiguous holdout. Reported here for WRIVA-pose Nerfacto and Splatfacto (full seven-row 75% matrix not re-run under the new 100%/90% packs).

| Method | Train budget | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|--------------|--------|--------|---------|
| WRIVA + NeRF | 100% pool (legacy holdout) | 15.63 | 0.315 | 0.729 |
| WRIVA + NeRF | **75%** of train pool | 14.44 | 0.295 | 0.737 |
| WRIVA + 3DGS | 100% pool (legacy holdout) | 14.12 | 0.324 | 0.556 |
| WRIVA + 3DGS | **75%** of train pool | 13.41 | 0.307 | 0.565 |

Paired stem deltas: [results/paired_splatfacto_100_vs_75_stems.csv](results/paired_splatfacto_100_vs_75_stems.csv) · Protocol: [docs/evaluation-protocol.md](docs/evaluation-protocol.md)

---

## Failure taxonomy

We tag GT|prediction composites with operational failure modes (`floaters`, `blur`, `dynamic_ghost`, `specular_glass`, …) across **100% / 90% / 75%** budgets so practitioners can interpret metrics that hide local catastrophes. Hard stems and failure emphasis differ by protocol (full-capture residual failures vs interleaved holdout vs legacy contiguous 75%).

| NeRF failure style | Splat failure style |
|--------------------|---------------------|
| Low-frequency blur, mushy facades | Shard-like Gaussians, high-contrast floaters |
| Smeared pedestrians | Absent or texture-replaced subjects |
| Over-smoothed glass | Non-physical reflection patterns |

Details: [docs/failure-taxonomy.md](docs/failure-taxonomy.md) · Sample tags: [results/failure_taxonomy_sample.tsv](results/failure_taxonomy_sample.tsv) · Panels: [assets/figures/failure_taxonomy/](assets/figures/failure_taxonomy/)

---

## Quick start

```bash
git clone https://github.com/ML-UVA/jhapl-nerf.git
cd jhapl-nerf

# Environment (Rivanna HPC)
conda env create -f environment/nerfstudio_environment.yml
conda activate ns2
pip install -e ./fsgr

# Export WRIVA scene → Nerfstudio pack (see data/README.md)
python scripts/wriva/export_nerfstudio.py "$WRIVA_SCENE" -o "$NERF_PACK" --mode input

# 100% full-capture matrix
bash wriva_work/scripts/submit_100pct_matrix.sh

# 90% interleaved holdout matrix
bash wriva_work/scripts/submit_interleaved_matrix.sh

# 75% capture stress (legacy locked contiguous packs)
bash wriva_work/scripts/submit_locked_v2_explicit_split_pipeline.sh
```

Full reproduction guide: [docs/reproduction.md](docs/reproduction.md)

---

## Repository layout

```
├── docs/                  # Evaluation protocol, results, taxonomy, reproduction
├── assets/figures/        # Measured result figures
├── results/               # Table CSV + taxonomy sample
├── wriva_work/scripts/    # Locked-split pipeline, COLMAP, metrics, plotting
├── fsgr/                  # Feature-Steered Gaussian Refinement (row 7)
├── ssas/                  # Related: Spatio-Semantic Anchor Splatting extension
├── scripts/wriva/         # WRIVA → Nerfstudio export
├── scripts/vggt/          # VGGT bundle preparation
└── environment/           # Conda + pip lockfiles
```

---

## Related extension: SSAS

[SSAS](ssas/) (Spatio-Semantic Anchor Splatting) extends this workflow to cross-altitude WRIVA captures with DINOv3 semantic tokens and MASt3R geometry. Separate benchmark track — not part of the main 7-row factorial table.

---

## Citation

If you use this benchmark or evaluation protocol, please cite the WRIVA dataset:

```bibtex
@dataset{wriva2024,
  title  = {WRIVA Public Data},
  publisher = {IEEE Dataport},
  doi    = {10.21227/cjk5-gf33},
  url    = {https://ieee-dataport.org/open-access/wriva-public-data}
}
```

---

## License

Code in this repository is provided for research reproducibility. WRIVA imagery is subject to the [IEEE DataPort terms](https://ieee-dataport.org/open-access/wriva-public-data).
