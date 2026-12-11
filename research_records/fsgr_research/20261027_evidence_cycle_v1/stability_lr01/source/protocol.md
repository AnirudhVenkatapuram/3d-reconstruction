# Evidence-led FSGR revision — 27 October 2026

Status: experimental implementation and finite validation-only pilot. No positive
quality result or novelty claim. Existing activation-mode defaults and completed
experiment snapshots remain available. The new paths are Nerfstudio-only; the
standalone trainer does not implement these options.

## What the literature supports

These are primary sources, checked 2026-10-27. The mechanisms below are not
evidence that their combination will improve WRIVA or DreamSim.

| Source | Finding relevant to FSGR | Decision and limit |
|---|---|---|
| [AbsGS, 2024](https://arxiv.org/abs/2404.10484) | Cancellation of projected positional gradients can prevent useful splitting. | Preserve native absolute-gradient support as a controlled baseline. Token magnitude is not a substitute for a correct density-control signal. |
| [Pixel-GS, ECCV 2024](https://arxiv.org/abs/2403.15530) | The pixel coverage and view aggregation used for growth matter; distance scaling can suppress near-camera floaters. | A Gaussian-center sample is only a first approximation. Footprint/contribution-weighted aggregation is a follow-up, not a mechanism claimed by this revision. |
| [SpotLessSplats, 2024](https://arxiv.org/abs/2406.20055) | Features combined with residual history help identify transient distractors; large residuals alone are not reliable static-scene supervision. | Do not call our feature/RGB disagreement map a confidence or static-surface mask. Preserve people/reflections in human review. Automatic transient masking could conflict with our recreation objective. |
| [Perceptual-GS, ICML 2025](https://arxiv.org/abs/2506.12400) | Perceptual sensitivity can guide primitive allocation under capacity constraints. | Include as prior art and a future external comparator. Generic perceptual or feature-guided densification is already established. |
| [VGGS, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/38074) | VGGT geometric priors work with anchor calibration and relative-depth consistency in sparse surface reconstruction. | Confidence/calibration-aware depth-order constraints are a plausible second stage. Its surface results do not establish that raw VGGT embeddings are a suitable appearance loss. |
| [SAD-GS, SIGGRAPH 2026](https://vcai.mpi-inf.mpg.de/projects/SAD-GS/) | Projected primitive extent versus multiscale image structure provides a targeted splitting signal. | Structure-guided splitting is strong prior art. Do not add transformer blocks merely to match the schematic; first compare error allocation to native continuation at matched capacity. |
| [Drop-In Perceptual Optimization, March 2026](https://arxiv.org/abs/2603.23297) | WD-R improves human preference and perceptual metrics across multiple 3DGS frameworks. Pixel fidelity regularizes texture-statistics matching. Loss magnitude affects densification, and feature objectives use a photometric warm-up. | Implement the published WD-R equation as a strong comparator, using the authors' WD package. Do not substitute VGGT into VGG WD and claim the same evidence. DreamSim improvement on WRIVA is untested. |
| [Perceptual Quality Densification, GCPR 2026](https://mcml.ai/publications/gkg%2B26/) | The institutional abstract describes artifact-aware quality prediction and multi-view Gaussian-level aggregation. | Close overlap with the broad FSGR premise. Only the abstract was available in this review; do not treat it as a reproduced method or detailed implementation source. |

The most directly relevant positive evidence for output quality is WD-R, rather
than arbitrary transformer attention extraction. The most actionable local
negative evidence is our 28–89x feature/photo RGB-gradient imbalance and the weak
or view-sensitive gains over native continuation. See the existing
`local_artifacts/fsgr_research/RESEARCH_STATUS.md` and
`20261019_diffuse_replication/CONCLUSION.md` outside this repository.

## Implemented candidate

Select `guidance_mode=residual`. This implements a falsifiable hypothesis:
**normalized feature disagreement, applied with a small gradient budget, is more
useful than unnormalized token-magnitude guidance.**

1. Frozen VGGT processes the current render and the actual training reference
   through identical preprocessing. Select early and late available aggregator
   outputs from the same forward; use equal-layer normalized token distances.
   These are multiple layers at one patch resolution, not a multiscale pyramid
   or trained semantic/structural decomposition.
2. Average feature errors on the patch grid, interpolate to image resolution,
   and form a detached priority map
   `RGB_error/(RGB_error+0.05) * feature_error/(feature_error+0.1)`.
   No per-image min/max normalization promotes tiny errors into salient regions.
   The map updates only on actual guide steps. It is sent to the existing
   projected-center density accumulator; it is not transformer attention.
3. Keep native L1+SSIM and auxiliary regularizers. For the feature term, cap
   the rendered-RGB gradient norm at 0.1 times the native reconstruction
   gradient norm, never amplifying weak gradients. A detached first-order
   surrogate avoids running the VGGT backward twice. This is an engineering
   stability heuristic, not a guarantee about parameter gradients, Adam
   updates, new-view consistency, or preservation of already-good views.
4. Use 3,000 photometric warm-up steps and a 1,000-step linear guidance ramp.
   At 30k-step continuation the ramp has already completed. The specific cap,
   ramp, layer choice and residual scales are hypotheses, not published optima.
5. An optional `max_gaussians` ceiling ranks clone/split candidates jointly by
   gradient-to-threshold ratio. It limits net growth, not temporary split
   allocation or initial point count. Use the same ceiling in matched arms.

The preset is `configs/residual_candidate.yaml`. Native photometric weighting
is deliberate in this experiment; static activation-weighted L1 would introduce
an additional intervention. No learned fusion, actual attention extraction,
multi-view geometric confidence, or new backbone is claimed.

## WD-R comparator and provenance

`reconstruction_objective=wd_r` implements paper Eq. 6:
`gamma * (WD_VGG16 + (1/0.09) * (0.8*L1 + 0.2*(1-SSIM)))`.
The initial settings use sigma=4 **pixels**, three upstream image scales, and
gamma=0.028, the paper's Mip-NeRF360 outdoor setting. The upstream API receives
`log2_sigma=2`. This explicit convention matters: an upstream example uses a
different example map, `log2_sigma=4`. The paper's complete 3DGS training source
was not present in its public project repository at inspection time, so this is
a documented objective adaptation, not a certified full-method reproduction.
WRIVA capacity matching and scale sensitivity still require measurement.

Use the authors' implementation:
[balle-lab/wasserstein-distortion](https://github.com/balle-lab/wasserstein-distortion),
commit `32e3da1b22b2a42c3f8a1cd6d1909732b47b284f`, Apache-2.0.
Its project requires Python >=3.12. The experiment snapshot on our Python 3.11
environment changes only `from typing import override` to
`from typing_extensions import override`; the original commit, license and
modified file hashes are recorded. No package or environment is globally
upgraded. Pretrained torchvision VGG16 weights are required, with no random
fallback. The preset is `configs/wd_r_comparator.yaml`.

## Finite first experiment and decision rules

Start from the **same actual VGGT-pose + Splatfacto 30k checkpoint** for all arms:
native continuation, the normalized/budgeted FSGR feature candidate, and WD-R.
Preserve the original Adam moments, counters, schedulers, fixed background,
camera parameters and training images. Vary no other knobs. Run a three-update
production canary first, then 300 additional updates per arm, one update-order
seed. This is a discovery screen, not replication or an architectural result.

At this checkpoint density refinement has already stopped. Thus this first
screen isolates the loss change at fixed topology and **does not test the new
density-control signal**. A subsequent from-scratch or pre-densification pilot
must compare stock ADC, activation ADC and residual ADC at a shared primitive
ceiling, with guidance loss independently ablated. Step-matched comparisons
must also report wall time; a time-matched comparison is required before an
efficiency claim.

The runner loads `test_mode=val`, verifies explicit validation filenames, and
produces baseline/final PSNR, SSIM, LPIPS and lossless pairs. DreamSim uses the
same pinned `open_clip_vitb32` evaluator as Paper 1. Reporting-test metrics are
not computed for candidate selection. The reconstruction training set still
intentionally includes reporting views: validation-only scoring here does not
turn that track into held-out generalization. Audit and report train/validation
overlap separately. Held-out results require the separate held-out track.

Advance only if finite-gradient and optimizer/topology audits pass, validation
mean DreamSim improves over both the frozen base and equal-step native
continuation, at least 80% of validation views do not worsen versus native,
and no view regresses beyond both 5% relative and 0.001 absolute DreamSim.
These are screening criteria, not statistical significance. Log all views and
failures; do not relax criteria after inspecting outcomes. Human review must
check facade detail, texture hallucination, people, glass and floaters. A
positive result next needs a fresh base training seed, matched reconstruction
and held-out protocols, additional captures/sites, and stronger external
comparators. t02 and t04 are captures of one campus, not two independent sites.

Success of WD-R without added VGGT guidance would favor the simpler objective.
Success of feature guidance would justify further testing, not automatically
establish a new publishable contribution. The open research direction is
whether capture/pose reliability can govern when and where learned guidance
helps, while preserving views that are already good; that distinction still
needs experiments and a broader novelty check.

## Authorized continuation and combination screen

The user authorized recording individual options, testing justified combinations,
and continuing the experiments. The first combination is WD-R plus normalized,
budgeted VGGT supervision (`wd_r_residual`). The hypothesis is complementarity
between VGG local texture statistics and VGGT spatial feature matching, not
merely increasing the total perceptual weight. The VGGT gradient cap remains
relative to native L1+SSIM in both the single and combined arms; WD-R does not
inflate that reference. Tests exercise a deliberately large WD gradient to
verify this condition.

Test this combination once at the same 300-step, fixed-topology discovery
budget. Reuse completed single-option controls with hashed source/result
provenance rather than rerunning unchanged computations. The implementation
change for the existing residual-only arm is algebraically identical because
its reconstruction objective remains native L1+SSIM. The combined arm must
pass the existing frozen/native gates and also beat both single-option means,
with the same per-view preservation criteria. Record every result even if the
combination fails. No reporting-test scoring or threshold relaxation is added.

Before examining the two guided full-run outcomes, native continuation had
increased validation DreamSim from 0.06367354 to 0.06854084 on the current
t02 VGGT-pose reconstruction base. This reinforces the frozen-base gate;
outperforming an unstable continuation alone is insufficient. If none of the
loss options qualifies, investigate update stability with an explicitly
paired control rather than adding more feature losses indiscriminately.


Finite continuation policy authorized by the user: after the combination result, replicate a qualified option on a fresh training seed43 base. If no option qualifies, run exactly one paired300-update stability screen with native and the lowest validation-DreamSim learned option at a common0.1 LR factor, preserving loaded Adam and scheduler progress. Replicate only if that screen passes the unchanged gates. At most two additional cohorts/four full GPU runs. No reporting-test scoring or threshold relaxation. Missing metrics/integrity failures stop advancement as execution issues, not negative method results. Additional captures and held-out evidence are needed after any successful screen.
