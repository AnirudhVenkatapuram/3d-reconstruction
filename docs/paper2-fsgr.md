# FSGR — generalization boundary

Feature-Steered Gaussian Refinement (FSGR) steers Splatfacto with a frozen VGGT feature prior (saliency-weighted L1, saliency-aware densification, perceptual tokens). Cameras stay **WRIVA poses**; VGGT is not the pose source here.

This study asks which components help **dense scene recreation**, which hurt, and how the dense ↔ missing-view tradeoff moves. FSGR is **outside** the main 3×2 pose×renderer factorial.

## Current evidence status — 27 October 2026

The tables below are **historical experiments**, not final paper evidence. Subsequent reruns exposed sensitivity to implementation controls and guide-target preprocessing; corrected targets and bounded guide gradients have not yet established a reliable FSGR improvement. Do not use the initial 0.112→0.100 / 0.359→0.382 narrative as the paper's conclusion without recovering its exact artifacts and confirming it under the corrected protocol.

Current discovery holds WRIVA poses fixed and uses matched reconstruction and held-out packs with identical validation/reporting identities, camera parameters and validation pixels. Reconstruction trains on 100 frames; held-out reconstruction trains on 85, excluding all five validation and ten reporting frames. These are coverage protocols, not different capture budgets. Validation selects settings; reporting scores remain unused for selection.

Continuation screens compare native Splatfacto, guidance-disabled FSGR and normalized saliency weighting, followed by controlled magnitude-rank, normalized-feature-contrast and RGB-edge guides. These isolate guide placement with perceptual/densification coefficients zero. They do not replace full training ablations. A candidate must beat both native and disabled-guidance controls with per-view checks; learned-feature value additionally requires beating the RGB-edge control. Further confirmation uses t04 with settings fixed; t02/t04 are captures of the same campus, not independent sites. Experiment state and immutable artifacts are recorded in [CURRENT.json](../../../local_artifacts/fsgr_research/CURRENT.json).

The locked magnitude-rank candidate failed confirmation on t04 and genuinely retrained t02 seed43 scenes. The discovery gain therefore does not establish a reliable improvement. Matched interpolated RGB/depth/opacity tours also retain foreground streaks and floaters; these diagnostic views have no ground-truth geometry.

A subsequent full-from-scratch control tests VGGT training-image depth priors with fixed WRIVA cameras, native photometry and native adaptive density control. It separates two geometric weights and two confidence masks, includes a native expected-depth rendering control, and retains the stronger ordinary native continuation as a reference. This is a new geometric-prior branch inspired by DNGaussian and VGGS, not the original three-component FSGR architecture or a reproduction of either paper. See [the method and controls](../fsgr/docs/wriva_geometry_control.md) and [the validation discovery record](../../../local_artifacts/fsgr_research/WRIVA_DEPTH_DISCOVERY.md). Negative variants and individual-view regressions remain in the record. No reporting-test result or publication claim follows from this discovery screen.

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

## Historical results (matched methods within each pack)

### Dense recreation (`train_incl`)

| Variant | PSNR ↑ | DreamSim ↓ |
|---------|--------|------------|
| A0 Splatfacto | 23.56 | **0.102** |
| A1 saliency L1 | 23.24 | 0.130 |
| A2 densify | 23.73 | 0.161 |
| A3 perceptual | 23.65 | 0.122 |
| A4 full FSGR | 23.88 | 0.201 |

### Dense vs interleaved (DreamSim ↓)

| Variant | train_incl | interleaved |
|---------|------------|-------------|
| A0 Splatfacto | 0.102 | 0.359 |
| A1 saliency L1 | 0.130 | **0.312** |
| A2 densify | 0.161 | 0.328 |
| A3 perceptual | 0.122 | 0.332 |
| A4 full FSGR | 0.201 | 0.339 |

**Historical reading.** On this facade, full FSGR did **not** beat plain Splatfacto on dense DreamSim. Some components improved interleaved scores relative to A0 within that pack. The historical columns score different view sets, so their aggregates do not isolate a coverage effect and should not be subtracted. The corrected paired protocols above are designed to test that effect.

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
