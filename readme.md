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

Comparing "WRIVA poses + NeRF" against "VGGT bundle + COLMAP + 3DGS" confounds pose error with renderer choice. This benchmark **separates** them using a **locked evaluation protocol**: identical 10 held-out test images (`image_000091`–`image_000100`) for every method.

```mermaid
flowchart TB
  subgraph data [Data prep]
    WRIVA[WRIVA IEEE DataPort] --> Export[export_nerfstudio.py]
    Export --> Splits[Locked splits 85/5/10]
  end
  subgraph poses [Pose sources]
    Splits --> P1[WRIVA export]
    Splits --> P2[COLMAP train-only SfM]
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
  render --> Eval[PSNR / SSIM / LPIPS on 10 test views]
  Eval --> Tax[Failure taxonomy]
```

---

## Results (100% training capture)

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | **15.63** ± 1.91 | 0.315 | 0.729 | 0.346* |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 14.12 ± 3.39 | 0.324 | **0.556** | 0.467* |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 11.45 ± 1.94 | 0.271 | 0.866 | 0.674 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 11.04 ± 1.19 | 0.213 | 0.791 | 0.683 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.57 ± 1.57 | **0.333** | 0.692 | **0.335** |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 14.21 ± 2.25 | 0.294 | 0.614 | 0.378 |
| 7 | FSGR | WRIVA + VGGT features | FSGR | 12.66 ± 2.70 | 0.293 | 0.649 | 0.560 |

\*DreamSim for rows 1–2 is still partial view coverage; PSNR/SSIM/LPIPS use the full 10-view set.  
Full analysis: [docs/results.md](docs/results.md) · Raw CSV: [results/paper_table_7row.csv](results/paper_table_7row.csv)

**Terminology:** WRIVA / COLMAP / VGGT are **pose sources**. Nerfacto / Splatfacto / FSGR are **view-synthesis methods**. VGGT rows export feedforward poses in a COLMAP-style format for Nerfstudio; they do **not** mean classical COLMAP SfM is run on top of VGGT. FSGR keeps **WRIVA poses** and uses VGGT only as a **feature** prior.

### Key findings

1. **NeRF favors PSNR; 3DGS favors LPIPS** — under identical WRIVA poses (rows 1–2), Nerfacto wins mean PSNR (+1.5 dB) while Splatfacto wins LPIPS (−0.17). Neither metric alone captures perceptual quality.

   ![PSNR vs LPIPS tradeoff](assets/figures/locked_v2_06_lpips_vs_psnr_bubbles.png)

2. **Pose quality dominates renderer choice** — COLMAP train-only SfM drops ~4 dB vs WRIVA export for both NeRF and splat (rows 3–4 vs 1–2). VGGT feedforward poses track WRIVA export closely on this scene (rows 5–6).

3. **Shared hard views** — stems `image_000093`, `image_000095`, `image_000096` appear in the worst-5 PSNR list for all WRIVA-pose runs. Scene difficulty, not pipeline choice, drives these failures.

   ![Per-view PSNR heatmap](assets/figures/locked_v2_04_psnr_heatmap.png)

4. **FSGR underperforms baseline splat** (row 7) — VGGT feature guidance does not compensate for pose or coverage limits on this scene.

---

## Failure taxonomy

We tag GT|prediction composites with operational failure modes (`floaters`, `blur`, `dynamic_ghost`, `specular_glass`, …) so practitioners can interpret metrics that hide local catastrophes.

| NeRF failure style | Splat failure style |
|--------------------|---------------------|
| Low-frequency blur, mushy facades | Shard-like Gaussians, high-contrast floaters |
| Smeared pedestrians | Absent or texture-replaced subjects |
| Over-smoothed glass | Non-physical reflection patterns |

Details: [docs/failure-taxonomy.md](docs/failure-taxonomy.md) · Sample tags: [results/failure_taxonomy_sample.tsv](results/failure_taxonomy_sample.tsv)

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

# Generate locked splits + run full 7-row matrix
bash wriva_work/scripts/submit_paper_matrix_pipeline.sh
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
