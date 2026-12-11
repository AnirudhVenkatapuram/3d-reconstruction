# Genuine-attention FSGR: first controlled t02 study

Follow-up: the [held-out important-region protocol](heldout_important_regions_protocol_20261028.md)
addresses the separate hypothesis of preserving task-important structures when
scoring views are excluded from teacher/student RGB training. It does not change
the frozen recreation cohort below.

Frozen before reconstruction-quality results, 28 October 2026. This is an
attention/allocation study, not a claim that the entire proposed architecture
has been validated. See the [architecture research audit](architecture_research_audit_20261028.md).

## Question and scope

Does actual VGGT attention improve Gaussian allocation beyond **current rendering
error alone**? This is the primary contrast: `attention_error_adc` versus
`error_adc`. Comparisons with native Splatfacto, guidance-disabled FSGR, and
spatially shifted attention check whether any change survives stronger controls.

All **100 canonical t02 images** are student training inputs, including all five
validation-designated and ten reporting-designated targets. All100 are also
eligible teacher inputs. The guide processes one target plus three observed
anchor images at a time; it does **not** process100 simultaneously. This is
observed-view recreation. It cannot establish unseen-view or sparse-view
generalization.

The intended local-detail and sparse-view benefits in the original idea remain
hypotheses. VGGT means **Visual Geometry Grounded Transformer**, not a VGG CNN /
transformer hybrid. Multiple transformer outputs are multiple layers, not
automatically multiple spatial resolutions. LPIPS already compares deep features.

## Data, preprocessing and attention definition

- Fixed WRIVA cameras and canonical reference pixels; no camera optimization.
- Native50,000-Gaussian random initialization, separately matched to true initial
  seeds42/43/44. Keeping this initialization is a deliberate first-phase control;
  it does not implement the optional SfM/coarse-cloud initialization in the idea.
- Each target is context slot0. Three distinct anchors are taken from four
  deterministic position/orientation farthest-point anchors; ordered membership
  for every image is recorded before image-quality evaluation.
- Actual frozen VGGT checkpoint and source identities are pinned. Official
  `load_and_preprocess_images(mode="pad")` uses aspect-preserving bicubic resize
  and white padding to518². Padding is removed from the guide maps before mapping
  them to full-photo coordinates. The student RGB is unchanged.
- In the last global block, reconstruct camera-query attention from the actual
  Q/K projections after Q/K normalization and RoPE. Softmax includes **all** keys,
  including special tokens. Average over heads and all four context-camera query
  rows, then extract the target's patch keys. This is a specific hypothesis, not
  attention rollout or a validated geometric-importance probability.
- Extract late-feature L2 magnitudes from the **same pass** as the attention map.
  This controls teacher context, preprocessing and precision between map types.
- Preserve raw maps, special/patch probability mass, source/destination mass and
  entropy. For allocation, invert padding and convert maps to tie-aware percentile
  ranks. These weights test spatial rankings, not calibrated confidence.
- The negative control is a fixed per-image cyclic shift of the stored attention
  map. It preserves the exact histogram and periodic local pattern while
  misaligning the map with the photograph. It is not pixelwise white-noise shuffle.

GPU extraction canary22112939 passed: hooked and unhooked early/final aggregator
outputs are bit-identical, RNG is unchanged and the teacher remains frozen.
All100 images have complete maps. The raw maps and probability diagnostics are
retained, so percentile normalization cannot hide diffuse attention.

## Dynamic reconstruction-error priority

For the actual training render and its native downscaled, background-composited
and masked target, compute detached channel-mean absolute RGB error. Pool to at
most37×37 cells. Convert error and attention to tie-aware ranks; the combined
priority is the reranked product of those ranks. Exactly zero-error coarse cells
are suppressed; a perfect reconstruction produces no extra error-driven growth.
The priority is interpolated to the actual rendering size and supplied only to
ADC. It adds no RGB-loss gradient.

This bounded rank-product is an explicit instantiation of “attention and error
together.” It is not the only possible instantiation and is not a reproduction
of another paper's loss. Ranking controls numerical strength approximately;
zero-error suppression and projection statistics can still change the priority
mean and final population. Those quantities are recorded.

The existing density rule remains `threshold_i = native_threshold / (1 + .25 *
mean_visible_priority_i)`. Native absolute-gradient collection, refinement
schedule, split/clone operations and opacity rules are retained. More points are
not themselves a positive result; capacity and computation are reported.

## Ten arms

| Arm | Allocation guide | Image-loss change |
|---|---|---|
| Native Splatfacto | Native | None |
| Guidance disabled | Native, FSGR dispatch path | None |
| Magnitude ADC | Matched-context feature-magnitude rank | None |
| Attention ADC | Genuine attention rank | None |
| Shifted attention ADC | Cyclically misaligned attention | None |
| Attention L1 | Native | Mean-normalized attention-weighted L1 |
| Attention ADC + L1 | Genuine attention rank | Same weighted L1 |
| Error ADC | Current RGB-error rank | None |
| Attention × error ADC | Reranked attention/error rank product | None |
| Shifted attention × error ADC | Misaligned attention with actual current error | None |

All active coefficients are0.25. All feature-loss coefficients are **zero** in
this phase, preserving an interpretable map test. The full figure's intermediate
feature-alignment objective requires a separate controlled follow-up. The old
beta0.1 feature-only and Full runs remain recorded as resource failures; they
are not replaced by better-looking short checkpoints.

## Execution and analysis

Ten seed42 correctness canaries each run601 updates, including the actual ADC
operation at600. All must pass initial-state, camera, native RGB, finite-gradient,
priority-resolution/detachment and resource checks before releasing **30 fixed
30,000-update runs**: ten arms × three initial seeds. All use A6000 GPUs and the
`ml_at_uva` account. Concurrent full jobs are limited to six.

The same5M resource-abort rule applies to every arm. It aborts a run before an
oversized population request; it does not clip, prune, resume or stop according
to image quality. Failures and missing results remain in the afterany collector.

DreamSim is primary; PSNR, SSIM, LPIPS, per-view deltas, Gaussian count and training
time are retained. The first collector scores only the five designated validation
views, which are intentionally observed training targets in this recreation
study. Reporting targets remain training inputs but are not used for repeated
configuration selection. No best-checkpoint or best-seed substitution is allowed.

Three seeds provide exploratory replication and are insufficient to promise a
statistically significant effect. Image views are correlated and must not be
treated as independent scene replications. Any promising configuration must be
locked before further seed/capture and reduced-context confirmation. Any final
claim about sparse views needs its own budget experiment.

## Frozen artifacts

- Cache plan, exact contexts, raw maps and GPU parity:
  `/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_global_attention_cache_v1`.
- Training plan/source and afterany collection:
  `/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_global_attention_ablation_v1`.
- Training plan SHA256:
  `25f015867ad9fb921d4e715d6a25befd246a5de2f5b69e883ac4b878ec44da7c`.
- Canary array22113254; all-pass release controller22113255.
- New extractor, detached-priority and runner integration suites:36 tests passed.

Prior experiments and the earlier HTML walkthrough remain intact as dated
snapshots. This study does not silently re-label their activation maps as actual
attention.

Execution update: all10 correctness canaries passed. Controller22113255 released full array22113852 (30 runs, concurrency6), with afterany collector22113853. Quality results were pending at release; canary success is not a reconstruction improvement.
