# Personal 3D Reconstruction Archive

Code, experiment records, papers, and results summaries from my 3D reconstruction work. Large datasets, checkpoints and renders are catalogued for separate Google Drive storage; they have not been uploaded yet.

**Paper 1:** [Are Successfully Registered Views Good Training Views?](papers/paper1/publication/README.md) includes the current manuscript, supplement, and score-level reproducibility package.

See [migration and storage status](migration/README.md) for provenance, included records, and remaining transfer steps. The original project documentation follows.

---

# WRIVA View Synthesis Benchmark

Factorial evaluation of **pose sources** × **view synthesizers** on real outdoor imagery from the [WRIVA Public Dataset](https://ieee-dataport.org/open-access/wriva-public-data) (DOI [10.21227/cjk5-gf33](https://doi.org/10.21227/cjk5-gf33)).

**Goal.** Show how **calibration, rendering representation, and capture geometry interact** — and how NeRF vs 3DGS fail differently on the same views. This is a diagnostic benchmark, not a leaderboard.

**Scenes.** Johns Hopkins APL outdoor facade (contiguous capture `t02`) and a same-campus **varying-altitude** track (`t04`).

![Aggregate metrics — nested 100% train](assets/figures/paper_table_nested_100pct_aggregate_bars.png)

---

## Design

Two independent axes are crossed under a **fixed evaluation protocol** (same scored views within each protocol):

| Axis | Options |
|------|---------|
| **Pose source** | WRIVA export · COLMAP SfM · VGGT feedforward |
| **View synthesis** | Nerfacto (NeRF) · Splatfacto (3DGS) |

```mermaid
flowchart TB
  subgraph data [Data prep]
    WRIVA[WRIVA IEEE DataPort] --> Export[export_nerfstudio.py]
    Export --> Master[Master sorted train/val/test]
    Master --> Nested[Nested train 100 / 90 / 75]
  end
  subgraph poses [Pose sources]
    Nested --> P1[WRIVA export]
    Nested --> P2[COLMAP SfM]
    Nested --> P3[VGGT feedforward]
  end
  subgraph render [View synthesis 3x2]
    P1 --> R1[Nerfacto]
    P1 --> R2[Splatfacto]
    P2 --> R3[Nerfacto]
    P2 --> R4[Splatfacto]
    P3 --> R5[Nerfacto]
    P3 --> R6[Splatfacto]
  end
  render --> Eval[PSNR / SSIM / LPIPS / DreamSim]
  Eval --> Tax[Failure taxonomy]
  Nested -.-> FSGR[FSGR study]
```

**Primary metric:** DreamSim (`open_clip_vitb32`). Also report PSNR / SSIM / LPIPS.

**FSGR** (Feature-Steered Gaussian Refinement) is a separate study on WRIVA poses + VGGT features — outside the 3×2 factorial. See [docs/paper2-fsgr.md](docs/paper2-fsgr.md).

---

## Protocols

### Nested capture budgets (primary)

One master sorted split. Budgets shrink **only** the training pool (`train_75 ⊂ train_90 ⊂ train_100`). Val/test stems stay identical, so aggregates are comparable across budgets.

| Budget | Role |
|--------|------|
| **100%** | Full training pool |
| **90%** | Mid capture-stress (same val/test) |
| **75%** | Lower capture-stress (same val/test) |

Typical `t02` counts: train **85 / 77 / 64**, val 5, test 10.  
Typical `t04` counts: train **300 / 275 / 237**, val 15, test 30.

### Topology ablation (separate)

**Interleaved** holdout changes *which* frames are test vs train. It is a missing-view / topology experiment — **not** a “90% capture budget.” Do not subtract interleaved aggregates from nested-budget tables.

### Scene recreation (`train_incl`)

Val/test stems remain listed for Nerfstudio eval splits, but those stems are **also** included in `train_filenames`. Use this when the scientific question is dense **scene recreation** rather than novel-view holdout. Packs: `*_nested_{100,90,75}_train_incl`.

Details: [docs/evaluation-protocol.md](docs/evaluation-protocol.md).

---

## Factorial core (3×2)

| Row | Method | Pose | Renderer |
|-----|--------|------|----------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto |

---

## Results at a glance

Full tables and discussion: [docs/results.md](docs/results.md).

### Novel-view holdout — `t02` nested budgets (DreamSim ↓)

Same locked test stems. CSVs: [`results/paper_table_nested_*.csv`](results/).

| Method | 100% | 90% | 75% |
|--------|------|-----|-----|
| WRIVA + NeRF | 0.359 | 0.407 | 0.404 |
| WRIVA + 3DGS | 0.403 | 0.416 | 0.383 |
| COLMAP + NeRF | 0.334 | 0.333 | 0.336 |
| COLMAP + 3DGS | **0.276** | **0.296** | 0.330 |
| VGGT + NeRF | 0.351 | 0.358 | 0.356 |
| VGGT + 3DGS | 0.291 | 0.314 | **0.300** |

### Scene recreation — `t02` train_incl (DreamSim ↓)

CSVs: [`results/train_incl/`](results/train_incl/).

| Method | 100% | 90% | 75% |
|--------|------|-----|-----|
| WRIVA + NeRF | 0.288 | 0.302 | 0.278 |
| WRIVA + 3DGS | 0.102 | 0.109 | **0.049** |
| COLMAP + NeRF | 0.287 | 0.290 | 0.279 |
| COLMAP + 3DGS | 0.113 | 0.120 | 0.053 |
| VGGT + NeRF | 0.235 | 0.288 | 0.305 |
| VGGT + 3DGS | **0.084** | **0.101** | 0.083 |

### Altitude stress — `t04` train_incl (DreamSim ↓)

Same campus, varying-altitude capture. CSVs: [`results/t04_train_incl/`](results/t04_train_incl/).

| Method | 100% | 90% | 75% |
|--------|------|-----|-----|
| WRIVA + NeRF | 0.596 | 0.615 | 0.598 |
| WRIVA + 3DGS | 0.217 | 0.220 | 0.184 |
| COLMAP + NeRF | 0.326 | 0.376 | 0.387 |
| COLMAP + 3DGS | **0.067** | **0.056** | **0.033** |
| VGGT + NeRF | 0.687 | 0.667 | 0.684 |
| VGGT + 3DGS | 0.401 | 0.244 | 0.374 |

On `t04`, classical COLMAP often fragments into multiple reconstructions; the pipeline keeps the **largest** component (~⅓ of train images). COLMAP rows therefore reflect a **successfully registered subset**, not full-flight coverage — an interaction between pose source and capture geometry, not a free win.

### FSGR component study (WRIVA poses)

On matched `train_incl` packs, **plain Splatfacto** is the strongest DreamSim baseline; full FSGR and densify-heavy variants often degrade reconstruction quality while changing the dense↔missing-view tradeoff. Tables: [`results/paper2_fsgr_*.csv`](results/) · writeup: [docs/paper2-fsgr.md](docs/paper2-fsgr.md).

---

## Failure taxonomy

GT|prediction composites are tagged with operational modes (`floaters`, `blur`, `dynamic_ghost`, `specular_glass`, …) so metrics that hide local catastrophes stay interpretable.

| NeRF failure style | Splat failure style |
|--------------------|---------------------|
| Low-frequency blur, mushy facades | Shard-like Gaussians, high-contrast floaters |
| Smeared pedestrians | Absent or texture-replaced subjects |
| Over-smoothed glass | Non-physical reflection patterns |

Details: [docs/failure-taxonomy.md](docs/failure-taxonomy.md) · Sample tags: [results/failure_taxonomy_sample.tsv](results/failure_taxonomy_sample.tsv) · Panels regenerate locally ([assets/figures/failure_taxonomy/README.md](assets/figures/failure_taxonomy/README.md); GT halves not shipped).

---

## Quick start

```bash
git clone https://github.com/ML-UVA/jhapl-nerf.git
cd jhapl-nerf

conda env create -f environment/nerfstudio_environment.yml
conda activate ns2
pip install -e ./fsgr

# Export a WRIVA scene → Nerfstudio pack
python scripts/wriva/export_nerfstudio.py "$WRIVA_SCENE" -o "$NERF_PACK" --mode input

# Nested novel-view packs (100 / 90 / 75)
bash wriva_work/scripts/generate_nested_budget_packs.sh
bash wriva_work/scripts/submit_nested_budget_matrix.sh

# Scene-recreation packs (train includes val/test stems)
TRAIN_INCL=1 bash wriva_work/scripts/generate_nested_budget_packs.sh

# Topology ablation (interleaved) — separate from capture budgets
bash wriva_work/scripts/submit_interleaved_matrix.sh

# Aggregate tables
python wriva_work/scripts/aggregate_nested_budget_tables.py
python wriva_work/scripts/aggregate_fsgr_paper2.py
```

Reproduction: [docs/reproduction.md](docs/reproduction.md) · Protocol: [docs/evaluation-protocol.md](docs/evaluation-protocol.md).

---

## Repository layout

```
├── docs/                  # Protocol, results, taxonomy, FSGR study, reproduction
├── assets/figures/        # Measured result figures
├── results/               # Nested / train_incl / t04 / FSGR CSVs + taxonomy sample
├── wriva_work/scripts/    # Pack gen, Slurm pipelines, COLMAP, metrics, aggregation
├── fsgr/                  # Feature-Steered Gaussian Refinement
├── ssas/                  # Related: Spatio-Semantic Anchor Splatting (separate track)
├── scripts/wriva/         # WRIVA → Nerfstudio export
├── scripts/vggt/          # VGGT bundle preparation
└── environment/           # Conda + pip lockfiles
```

---

## Related extension: SSAS

[SSAS](ssas/) (Spatio-Semantic Anchor Splatting) extends this workflow to cross-altitude WRIVA captures with DINOv3 semantic tokens and MASt3R geometry. Separate track — not part of the main factorial table.

---

## Citation

If you use this benchmark or evaluation protocol, please cite the WRIVA dataset:

```bibtex
@dataset{wriva2024,
  title     = {WRIVA Public Data},
  publisher = {IEEE Dataport},
  doi       = {10.21227/cjk5-gf33},
  url       = {https://ieee-dataport.org/open-access/wriva-public-data}
}
```

---

## License

Code in this repository is provided for research reproducibility. WRIVA imagery is subject to the [IEEE DataPort terms](https://ieee-dataport.org/open-access/wriva-public-data).
