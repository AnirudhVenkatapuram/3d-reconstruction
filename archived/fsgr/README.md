# FSGR — Feature-Steered Gaussian Refinement

Feature-steered 3D Gaussian splatting on Nerfstudio's `splatfacto`, guided by a frozen VGGT feature prior.

![Feature-Steered Gaussian Refinement architecture](assets/fsgr_architecture.png)

## Evidence-led experimental revision (27 October 2026)

The original diagram is conceptual. The default implementation uses frozen
VGGT activation proxies, not extracted attention weights or learned feature
fusion. A new opt-in `guidance_mode=residual` computes live render/reference
feature disagreement, uses normalized features and a bounded auxiliary RGB
gradient, and can steer growth under a common Gaussian ceiling. It uses native
photometric weighting and does not need an offline feature cache. A separate
`reconstruction_objective=wd_r` adapts the published WD-R objective using the
authors' VGG Wasserstein implementation as a comparator.

Neither new path has an established quality advantage. See the
[literature evidence, implementation limits and fixed pilot protocol](docs/evidence_based_revision.md),
[candidate settings](configs/residual_candidate.yaml), and
[WD-R comparator settings](configs/wd_r_comparator.yaml).
These options currently apply to the Nerfstudio plugin, not the standalone rig.
The initial pilot compares losses at fixed topology; it cannot validate density
control. Existing activation-mode defaults are retained for reproducibility.

The WRIVA magnitude-rank candidate subsequently failed fixed-setting capture
and initial-seed replication. A separate experimental `guidance_mode=depth`
now tests training-only VGGT geometric priors with native photometry and native
density control. The initial low-weight mean gain has failed per-view
preservation checks and is undergoing diagnostic replication. Optional
separate depth renders isolate shape gradients and density-statistic effects.
See [the geometric-prior controls and attribution limits](docs/wriva_geometry_control.md).
These branches do not establish an improvement to the original architecture.

## TL;DR

Ordinary 3D Gaussian training treats every pixel about the same, so sky, blank pavement, and detailed facade all compete equally for model capacity. FSGR asks a vision model which parts of each photo matter, then spends more effort reconstructing those parts (edges, windows, signs, structure) and less on empty or uniform background.

## Motivation

Outdoor images are dominated by large, low-information regions while the geometry you usually care about lives in a smaller set of high-frequency, structurally salient areas. Standard photometric 3DGS optimization is roughly uniform over pixels, so densification and L1 both spend budget wherever gradients fire, including bland regions that are easy to fit but add little to a usable reconstruction.

FSGR uses a frozen feedforward vision backbone (VGGT) as a **spatial prior** for that allocation, while keeping whatever camera poses you already trust (for example a dataset export or SfM). VGGT is not used as a pose estimator here. The prior enters training in three places:

1. **Where to put primitives.** Saliency lowers the densify-grad threshold on salient Gaussians, so the cloud grows earlier on structure and later on background.
2. **What errors to punish.** Photometric L1 is soft-weighted by the same map, so facade residuals cost more than empty-sky residuals.
3. **What appearance to match.** A VGGT perceptual term (cosine + L2 on aggregator tokens) pulls the render toward feature-consistent appearance beyond per-pixel RGB.

## What it is

FSGR is a **view-synthesis** method: same Gaussian scene representation as splatfacto, plus VGGT-guided densification and losses.

| Piece | Role |
|-------|------|
| **Guide** | Precomputed VGGT saliency / attention maps and perceptual tokens |
| **Scene** | 3D Gaussian Splatting with feature-steered adaptive density control |
| **Objective** | Saliency-weighted L1 (+ SSIM) and a VGGT perceptual loss |

Cameras stay external to VGGT. If you already have poses, FSGR keeps them and only uses VGGT as feature guidance.

## How it works

1. **Precompute (offline).** Run frozen VGGT on training views. Cache saliency / attention maps and perceptual tokens under `<PACK>/fsgr_cache/`.
2. **Feature-steered densification.** During Adaptive Density Control, saliency modulates the grow threshold (`base / (1 + λ · saliency)`), so Gaussians densify sooner where the guide is strong.
3. **Multi-loss update.** Each step optimizes  

   `Total Loss = α · L1_(saliency-weighted) + β · L_perceptual_VGGT`  

   with defaults `α = 1.0`, `β = 0.1`. The perceptual term compares VGGT tokens of the current render to cached GT-side tokens.
4. **Iterate** until training stops, same as splatfacto otherwise.

Without a feature cache, FSGR falls back to ordinary splatfacto behavior (no saliency steering, no perceptual term).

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

## Run

```bash
export NERF_PACK=/path/to/your_nerfstudio_pack
bash fsgr/scripts/submit_fsgr_pipeline.sh
```

Pipeline:

1. **Precompute** — VGGT features → `<PACK>/fsgr_cache/`
2. **Train** — `ns-train fsgr` → `<PACK>/fsgr_outputs/`
3. **Metrics** — evaluate the trained model on the pack's held-out views

## Artifact paths

| Artifact | Path |
|----------|------|
| VGGT feature cache | `<PACK>/fsgr_cache/` |
| Trained model | `<PACK>/fsgr_outputs/` |

## Ablations and protocols

Component ablations (A0–A4), hyperparameter sweeps, and dense vs interleaved comparisons are documented in [`docs/paper2-fsgr.md`](../docs/paper2-fsgr.md). Submitter: `fsgr/scripts/submit_fsgr_paper2.sh`.

On matched WRIVA-pose packs, plain Splatfacto is often the strongest DreamSim baseline for dense recreation; use the ablation tables to isolate which FSGR knobs help or hurt.

## Tests

```bash
cd fsgr && pytest -q
```

CPU-only; mocks VGGT with deterministic synthetic features.

## Corrected reconstruction rerun

The corrected implementation preserves image gradients through frozen VGGT,
registers saliency at every render resolution, and normalizes saliency L1
weights to unit mean. Set `normalize_saliency_weights=False` to reproduce the
legacy photometric scaling. VGGT weight/forward errors now stop training
instead of silently returning random features or skipping the perceptual term.

The perceptual target now defaults to `perceptual_target_source=matched_gt`:
the actual downsampled, masked, composited training GT uses the same resize
and frozen VGGT path as rendered RGB. This adds one no-grad teacher forward
per perceptual step. `perceptual_target_source=cached` reproduces historical
original-image/Lanczos targets, which have a nonzero loss even at perfect
training GT. Target alignment alone does not address excessive feature
gradient magnitude. Completed experiment snapshots retain their old behavior.

From the `ns2` environment:

```bash
python fsgr/scripts/submit_fsgr_corrected.py \
  --run-dir /home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128 \
  --account ml_at_uva
```

This snapshots FSGR, VGGT source, and metric scripts; checks cache coverage;
then submits a GPU preflight and six 30,000-step runs: Splatfacto, an FSGR
control with feature knobs disabled, and A1–A4. Each training job depends on
a successful real-VGGT gradient/registration check and three-step full-model
smoke test. Each evaluation depends on its training job and computes
PSNR/SSIM/LPIPS plus DreamSim `open_clip_vitb32` on the intended shared test
views. New checkpoints and metrics use a separate `fsgr_corrected_*` directory
in the existing pack. No hyperparameter sweeps are submitted.

Use `--prepare-only` to inspect the manifest before submission. Job IDs and
submission failures are recorded in `submission.json`; rerunning the command
reuses accepted job IDs. A timed-out submission needs a Slurm check before a
retry. Source checksums are verified again on each GPU job.

Jobs use the existing `slurm_common.sh` activation for the installed `ns2`
environment, with a direct Python-path fallback. No Miniforge module load is
required. Jobs require GCC 11.4 and the available CUDA 12.8 module and verify
`nvcc` before loading gsplat. The old CUDA 12.4.1 module is no longer available.


## Genuine-attention and current-error study (28 October 2026)

The first implementation of the revised architecture is isolated from the old
experiments. Read the [research audit](docs/architecture_research_audit_20261028.md),
[revised architecture](docs/fsgr_attention_architecture_20261028.svg), and
[frozen t02 protocol](docs/global_attention_t02_protocol_20261028.md).
The [actual map preview and independent audit](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261028_attention_map_audit/index.html)
show genuine camera-query global attention alongside same-pass activation maps.

This phase trains on all100 t02 images, deliberately including validation and
reporting targets in student and teacher inputs. It isolates attention-only,
error-only, attention×error and shifted-map ADC, plus attention L1 and ordinary
controls, using three initial seeds. Feature loss is disabled in this first
component study. A frozen source/plan and all-pass601-update correctness gate
precede30 fixed30k runs on A6000 under `ml_at_uva`. It is a recreation test, not
an established sparse-view benefit or a validated full FSGR result.

Reproducible entry points: `scripts/prepare_global_attention_cache.py` and
`scripts/submit_global_attention_ablation.py`. Existing source snapshots and
prior negative results remain intact.
