# FSGR — Feature-Steered Gaussian Refinement

Implements feature-steered 3D Gaussian splatting on top of Nerfstudio's `splatfacto`, guided by precomputed VGGT saliency / attention tokens.

![Feature-Steered Gaussian Refinement architecture](assets/fsgr_architecture.png)

## What it is

FSGR is a **view-synthesis** method, not a pose estimator. It keeps the same **WRIVA export cameras** as baseline Splatfacto and uses **VGGT only as a frozen feature prior**:

- **Guide:** multi-scale VGGT features → global attention maps + saliency maps  
- **Scene:** 3D Gaussian Splatting with feature-steered adaptive density control  
- **Result:** photometric L1 (optionally saliency-weighted) + a VGGT perceptual loss on render vs GT

So row 7 in the WRIVA benchmark is *not* “VGGT poses + 3DGS.” It is **WRIVA poses + VGGT-guided splat optimization**.

## How it works

1. **Precompute (offline).** Run a frozen VGGT-hybrid backbone on training views. Cache saliency / attention maps and perceptual tokens under `<PACK>/fsgr_cache/`.
2. **Feature-steered densification.** During Adaptive Density Control, saliency lowers the densify threshold in important regions (`densify_grad_thresh / (1 + λ · saliency)`), so Gaussians grow where the guide says structure/semantics matter.
3. **Multi-loss update.** Each step renders the current splat cloud and optimizes  

   `Total Loss = α · L1_(saliency-weighted) + β · L_perceptual_VGGT`  

   with defaults `α = 1.0`, `β = 0.1`. The perceptual term matches VGGT aggregator tokens of the render to cached GT tokens (cosine + L2), so the cloud is pulled toward VGGT-consistent appearance, not only per-pixel RGB.

4. **Iterate.** Attention-guided densification and saliency-guided Gaussian updates refine the cloud until training stops (same held-out eval stems as the rest of the factorial table).


FSGR is best on **PSNR / SSIM / LPIPS** under full capture. Intuition:

- **Same strong pose as WRIVA splat** — unlike VGGT+3DGS (row 6), FSGR does not swap in feedforward poses, so it avoids pose-error compounding while still using VGGT.
- **Splat representation, not NeRF** — NeRF rows stay ~16 dB; FSGR inherits 3DGS’s ability to fit high-frequency outdoor detail.
- **Where to put Gaussians** — saliency-steered densification spends capacity on facade / structure instead of wasting splits on empty sky or uniform asphalt.
- **What to match** — the VGGT perceptual term regularizes beyond L1, which shows up as better SSIM/LPIPS than plain WRIVA splat (23.13 → 25.64 PSNR, 0.711 → 0.784 SSIM, 0.353 → 0.276 LPIPS).

Caveat: under **90% interleaved holdout**, FSGR no longer leads (missing-frame extrapolation is still hard; see the main README). The 100% win is a **full-capture reconstruction** result, not a claim of novel-view robustness.

## Layout

```
fsgr/
├── pyproject.toml
├── configs/default.yaml
├── fsgr/                    # Python package
│   ├── vggt_backbone.py
│   ├── feature_cache.py
│   ├── losses.py
│   ├── model.py
│   └── standalone/          # gsplat-only ablation rig
├── scripts/                 # SLURM pipeline
└── tests/
```

## Install

```bash
conda activate ns2
pip install -e ./fsgr
ns-train fsgr --help
```

## Run on a benchmark pack

```bash
export NERF_PACK=/path/to/t02_v01_s00_input_100pct
bash fsgr/scripts/submit_fsgr_pipeline.sh
```

Pipeline chains three Slurm jobs:

1. **Precompute** — VGGT features → `<PACK>/fsgr_cache/`
2. **Train** — `ns-train fsgr` → `<PACK>/fsgr_outputs/`
3. **Metrics** — same eval protocol as rows 1–2

## Artifact paths

| Artifact | Path |
|----------|------|
| VGGT feature cache | `<PACK>/fsgr_cache/` |
| Trained model | `<PACK>/fsgr_outputs/` |

**Note:** FSGR uses **WRIVA export poses** (same as baseline splat). VGGT supplies feature guidance only, not camera poses.

## Tests

```bash
cd fsgr && pytest -q
```

CPU-only; mocks VGGT with deterministic synthetic features.
