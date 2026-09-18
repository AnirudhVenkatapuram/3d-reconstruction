# FSGR — generalization boundary

Feature-Steered Gaussian Refinement (FSGR) steers Splatfacto with a frozen VGGT feature prior (saliency-weighted L1, saliency-aware densification, perceptual tokens). Cameras stay **WRIVA poses**; VGGT is not the pose source here.

This study asks which components help **dense scene recreation**, which hurt, and how the dense ↔ missing-view tradeoff moves. FSGR is **outside** the main 3×2 pose×renderer factorial.

## Protocols

| Protocol | Pack | Role |
|----------|------|------|
| `train_incl` | `t02_v01_s00_input_nested_100_train_incl` | Dense recreation (val/test stems also in train) |
| `interleaved` | `t02_v01_s00_input_locked_v2_100_interleaved` | Topology missing-view stress — not a capture budget |
| `nested_100` (optional) | `t02_v01_s00_input_nested_100` | Stricter novel-view holdout contrast |

Baseline: **Splatfacto** with the same WRIVA poses. Primary metric: DreamSim (`open_clip_vitb32`).

## Ablations

| ID | Setting | Knobs |
|----|---------|-------|
| A0 | Plain Splatfacto | Paper 1 / train_incl WRIVA+3DGS row |
| A1 | Saliency-weighted L1 only | `weighted=True`, densify λ = 0, β = 0 |
| A2 | Densify-saliency only | `weighted=False`, densify λ = 2, β = 0 |
| A3 | Perceptual only | `weighted=False`, densify λ = 0, β = 0.1 |
| A4 | Full FSGR | defaults |

One-at-a-time sweeps around defaults: β ∈ {0.05, 0.2}, densify λ ∈ {1, 4}, saliency L1 λ ∈ {0.5, 2}.

## Results (matched packs)

### Dense recreation (`train_incl`)

| Variant | PSNR ↑ | DreamSim ↓ |
|---------|--------|------------|
| A0 Splatfacto | 23.56 | **0.102** |
| A1 saliency L1 | 23.24 | 0.130 |
| A2 densify | 23.73 | 0.161 |
| A3 perceptual | 23.65 | 0.122 |
| A4 full FSGR | 23.88 | 0.201 |

### Dense vs interleaved (DreamSim ↓)

| Variant | train_incl | interleaved | Δ (interleaved − dense) |
|---------|------------|-------------|-------------------------|
| A0 Splatfacto | 0.102 | 0.359 | 0.257 |
| A1 saliency L1 | 0.130 | **0.312** | 0.182 |
| A2 densify | 0.161 | 0.328 | 0.166 |
| A3 perceptual | 0.122 | 0.332 | 0.210 |
| A4 full FSGR | 0.201 | 0.339 | 0.138 |

**Reading.** On this facade, full FSGR does **not** beat plain Splatfacto on dense DreamSim. Densify-heavy settings tend to hurt recreation. Some components narrow the dense↔interleaved gap or improve interleaved relative to A0, without recovering A0’s recreation score. Treat FSGR as a **boundary / component** study.

CSVs: [`paper2_fsgr_train_incl.csv`](../results/paper2_fsgr_train_incl.csv) · [`paper2_fsgr_interleaved.csv`](../results/paper2_fsgr_interleaved.csv) · [`paper2_fsgr_nested_100.csv`](../results/paper2_fsgr_nested_100.csv).

## Reproduce

```bash
TRAIN_INCL=1 bash wriva_work/scripts/generate_nested_budget_packs.sh

PROTOCOL=train_incl bash fsgr/scripts/submit_fsgr_paper2.sh
PROTOCOL=train_incl RUN_SWEEPS=1 SWEEPS_ONLY=1 bash fsgr/scripts/submit_fsgr_paper2.sh
PROTOCOL=interleaved bash fsgr/scripts/submit_fsgr_paper2.sh

python wriva_work/scripts/aggregate_fsgr_paper2.py
```

Method details: [`fsgr/README.md`](../fsgr/README.md).

## Scope

- Same WRIVA poses for all variants (pose source held fixed)
- Single-facade emphasis unless extended to additional WRIVA themes
- Not a claim that FSGR dominates every scenario or belongs in the Paper 1 factorial table
