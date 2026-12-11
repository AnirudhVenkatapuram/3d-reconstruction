---
title: "Calibration and Rendering in Outdoor View Synthesis: A Fixed-View Factorial Study"
date: "Working draft — 19 October 2026"
lang: en
---

> **Draft status.** Quantitative tables below use audited existing results. The training-budget split problem is resolved. Remaining configuration differences make these **pilot pipeline comparisons**, pending the harmonized experiments described in Section 7. Qualitative claims are limited to a newly inspected six-cell example; historical annotations have not been transferred to the corrected runs. Author list, affiliations, venue format, and acknowledgments remain to be supplied.

# Abstract

Outdoor view synthesis depends on camera calibration, rendering representation, and the views available during reconstruction. We organize a factorial study of three calibration sources—WRIVA reference exports, COLMAP, and VGGT—and two renderers—Nerfacto and Splatfacto. A master split fixes validation and test views while nested training subsets retain 100%, 90%, and 75% of the training pool. DreamSim is the primary metric, with PSNR, SSIM, and LPIPS reported alongside it. In the current single-seed pilot on one held-out outdoor capture, the mean DreamSim difference between Splatfacto and Nerfacto at full training budget is +0.044 with WRIVA calibration, −0.059 with COLMAP, and −0.060 with VGGT; lower is better. Thus, the observed renderer ordering depends on the calibration pipeline. These estimates remain subject to configuration differences, including camera refinement and Gaussian densification settings. A matched-view inspection illustrates diffuse detail loss in Nerfacto and more localized streaking and misplaced structure in Splatfacto. A separate varying-altitude reconstruction experiment exposes incomplete calibration coverage. The study motivates joint reporting of perceptual fidelity, failure appearance, calibration coverage, and evaluation protocol, rather than a universal method ranking.

# 1. Introduction

Reconstructing an outdoor site from casually acquired photographs combines several estimation problems. A pipeline must recover camera parameters, learn scene appearance and geometry, and render views whose visibility may differ from the training observations. Vegetation, glass, repetitive facade patterns, changing viewpoints, and transient people challenge different parts of this process. A scalar image-quality score describes the final error but does not identify which part of the pipeline made the view difficult.

Comparing pipelines that change both camera calibration and rendering representation makes interpretation particularly difficult. An improvement can reflect a better calibration estimate, a representation better suited to the available views, different optimization settings, or a different subset of successfully reconstructed cameras. Even nominally identical training fractions can answer different questions if their held-out images differ.

We address this interpretability problem through a 3×2 design: WRIVA, COLMAP, and VGGT calibration sources are each paired with Nerfacto and Splatfacto. A locked master split supports paired evaluation on the same target images. Training budgets are nested subsets of the training pool; a contiguous-versus-interleaved split comparison is analyzed separately. This distinction makes the denominator of each comparison explicit.

The intended contribution is a diagnostic benchmark of outdoor capture conditions. The factorial design itself has close precedents. In particular, [NVS-HO](https://arxiv.org/html/2602.05822v1) already evaluates COLMAP/VGGT with Nerfacto/Splatfacto for handheld objects, and [Meza et al.](https://arxiv.org/html/2603.20428v2) benchmark calibration strategies through NeRF and GS rendering. Our proposed distinction is the combination of fixed-view training-budget analysis, outdoor reference calibration, coverage reporting, and a reproducible account of how the same views fail across pipelines.

This draft develops three elements: a precisely defined comparison protocol; descriptive evidence that renderer ordering varies with the calibration pipeline; and operational failure labels linked to specific target views and result artifacts. The current evidence comprises one held-out capture and supplementary reconstruction experiments. Claims about broad interaction effects await further controls and replication.

# 2. Related work

**Calibration and downstream reconstruction.** [COLMAP](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) provides an incremental SfM pipeline, while [VGGT](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html) jointly predicts camera and scene geometry through a feedforward model. Our VGGT pipeline exports its predictions in a COLMAP-compatible format; the file format does not imply that classical COLMAP reconstruction refines those predictions.

**Calibration-sensitive rendering benchmarks.** NVS-HO provides a particularly close design precedent in a different capture domain. [Princeton365](https://arxiv.org/html/2506.09035v1) also compares reference and COLMAP poses with Nerfacto and Splatfacto, including cases where COLMAP fails. These works motivate treating camera coverage as an outcome. Our proposed study concentrates on matched outdoor views and explicitly separates training-pool reduction from evaluation-view placement.

**Consistent evaluation and capture support.** [NerfBaselines](https://arxiv.org/abs/2406.17345) studies the importance of consistent protocols for comparing NVS methods. [Nerfbusters](https://arxiv.org/abs/2304.10532) addresses artifacts in casually captured NeRFs and evaluates behavior away from the training trajectory. These precedents caution against interpreting every-Nth-frame evaluation as a complete measure of reconstruction robustness. A prefix reduction of a capture sequence also changes the spatial support of the training views, which we disclose rather than treating it as uniform image thinning.

**Outdoor and perceptual evaluation.** The [ULTRRA challenge](https://sites.google.com/view/ultrra-wacv-2025) already combines WRIVA imagery, calibration challenges, altitude variation, and DreamSim scoring. We inherit this domain and metric choice. [DreamSim](https://arxiv.org/abs/2306.09344) is a learned perceptual distance; our use of its `open_clip_vitb32` variant is not a new perceptual metric. [GS-QA](https://arxiv.org/abs/2502.13196) provides subjective assessment of GS videos and objective metrics. Our still-image scores and exploratory annotations do not substitute for a human preference study.

# 3. Benchmark design

## 3.1 Factors and scope

The core design crosses three calibration sources with two rendering implementations.

| Calibration source | Nerfacto | Splatfacto |
|---|---|---|
| WRIVA reference export | WRIVA + NeRF | WRIVA + 3DGS |
| COLMAP SfM | COLMAP + NeRF | COLMAP + 3DGS |
| VGGT feedforward | VGGT + NeRF | VGGT + 3DGS |

“NeRF” and “3DGS” in the tables denote these specific implementations. Differences between them cannot establish a result for every member of either representation family. “Calibration source” includes the exported camera model and estimated intrinsics as well as extrinsics; it does not denote an isolated intervention on camera rotation or translation.

The primary capture is `t02_v01_s00_input`, an outdoor campus facade sequence containing 100 frames. A second, varying-altitude campus capture, `t04`, is available only under the reconstruction protocol in this snapshot. FSGR is excluded from the six factorial cells and reserved for a separate extension.

## 3.2 Master split and nested training budgets

Sort `t02` frames by image stem. The first 85 form the master training pool, the next five form validation, and the final ten form test. For budget fraction b, retain the first ceil(85b) training stems. The nesting is deterministic:

| Nominal training budget | Training frames | Validation frames | Test frames | Training-stem range |
|---|---:|---:|---:|---|
| 100% | 85 | 5 | 10 | `image_000001`–`image_000085` |
| 90% | 77 | 5 | 10 | `image_000001`–`image_000077` |
| 75% | 64 | 5 | 10 | `image_000001`–`image_000064` |

Validation stems are `086`–`090`, and test stems are `091`–`100`, with the same zero-padding convention. Validation/test transforms are byte-identical across budgets. No validation or test stem appears in the primary renderer training lists. All 18 core metric files score exactly these ten test images.

The percentages refer to the **master training pool**, not all captured images. Rounding yields actual retained fractions of 100%, 90.6%, and 75.3%. The current subset rule shortens the sequence prefix, increasing the gap to the fixed tail test views. Consequently, this experiment measures reduced training capture jointly with changed trajectory support. It does not isolate image count at fixed spatial coverage.

COLMAP registration reduces the usable training sets to 84/75/63 images at the three budgets; WRIVA and VGGT retain 85/77/64. We report these failures as pipeline outcomes. An additional intersection-of-training-frames experiment would be needed to hold the actual training identities constant across calibration sources.

## 3.3 Calibration and held-out information

WRIVA supplies the reference calibration. COLMAP is rebuilt for each nested budget using the budget's training images; validation/test cameras are subsequently registered. Logs confirm fresh reconstructions and successful registration of all ten `t02` test cameras at every budget. The holdout-registration stage also runs bundle adjustment, so the final calibration is influenced by held-out observations.

VGGT inference uses all images retained in each pack: training plus validation and test, for totals of 100/92/79 images. Held-out images therefore participate in its joint camera/geometry estimation. The renderer training split remains disjoint, but the current experiment is **held out for renderer fitting, with held-out-image-assisted calibration**. It is not an experiment in reconstructing a scene without access to the target images during calibration.

This distinction is part of the benchmark specification. A stricter training-only calibration track would reconstruct the scene from training images and localize targets against frozen training geometry, without joint target-conditioned reconstruction or refinement of the training solution.

## 3.4 Rendering and optimization

Existing runs use 30,000 training iterations, a factor-four input downscale, and machine seed 42. Final metric files identify checkpoint step 29,999. Equal iteration counts do not imply equal compute or convergence.

The saved configurations reveal differences that must accompany the pilot results:

| Setting | WRIVA + Nerfacto | COLMAP/VGGT + Nerfacto | WRIVA + Splatfacto | COLMAP/VGGT + Splatfacto |
|---|---|---|---|---|
| Camera optimization | `SO3xR3` | `SO3xR3` | off | off |
| Collider enabled | false | true | true | true |
| Alpha culling threshold | — | — | 0.005 | 0.1 |
| Densification gradient threshold | — | — | 0.0004 | 0.0008 |

Thus the present matrix crosses **pipeline configurations**, rather than changing only calibration within an otherwise identical renderer. Camera refinement can also alter the supplied Nerfacto training poses. We retain the existing measurements as pilot evidence and do not assign their differences exclusively to initial calibration or representation. The harmonized core should use a common configuration within each renderer across pose sources, with camera optimization controlled explicitly.

The saved reference composites also differ in their image grids: WRIVA + Splatfacto uses 1007×755 reference halves, while the other five cells use 1008×756. The target identities are matched, but preprocessing is not pixel-identical. These pilot contrasts therefore include a preprocessing difference that must be harmonized before a strictly controlled comparison.

Splatfacto configurations request 3D points and set `random_init=false`, but these settings alone do not prove that a point cloud was loaded. Initialization provenance must be recorded from the actual loader/run before attributing effects to SfM or VGGT geometry.

## 3.5 Metrics and paired analysis

The primary endpoint is mean DreamSim using `open_clip_vitb32`. PSNR and SSIM are higher-is-better; LPIPS and DreamSim are lower-is-better. We preserve the existing evaluation implementation and recompute every reported aggregate from per-image values. Reported ± values are population standard deviations **across test images**, not standard errors, confidence intervals, or variation across training seeds. The protocol requests `dreamsim==0.2.1`, but these raw outputs record the version as `unknown`; the type is recorded and checked, while exact package/checkpoint provenance requires completion.

For each calibration p and budget b, define the paired renderer contrast

$$
\Delta_{p,b}=\frac{1}{|S|}\sum_{i\in S}
\left[D(I_i,\hat{I}_{i,p,\mathrm{Splatfacto},b})-
D(I_i,\hat{I}_{i,p,\mathrm{Nerfacto},b})\right],
$$

where S is the same ten target images. Negative values favor Splatfacto. Differences in this contrast across calibration sources describe a non-additive pattern in the observed pipeline results. With one capture and one training seed per cell, we do not claim population-level statistical interaction. Adjacent frames are correlated observations, not independent scene replicates.

# 4. Quantitative results

## 4.1 Full training pool

**Table 1.** `t02`, renderer-held-out protocol, 100% master training budget. Entries are mean ± across-view standard deviation, n=10. All rows use the same target identities; configuration differences are specified in Section 3.4. No universal winning method is inferred.

<!-- BEGIN GENERATED TABLE_FULL -->
| Pipeline | DreamSim ↓ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| WRIVA + NeRF | 0.359 ± 0.122 | 15.30 ± 1.74 | 0.313 ± 0.063 | 0.718 ± 0.088 |
| WRIVA + 3DGS | 0.403 ± 0.174 | 14.23 ± 2.67 | 0.307 ± 0.098 | 0.554 ± 0.125 |
| COLMAP + NeRF | 0.334 ± 0.088 | 15.03 ± 1.95 | 0.340 ± 0.075 | 0.706 ± 0.085 |
| COLMAP + 3DGS | 0.276 ± 0.102 | 14.88 ± 1.63 | 0.319 ± 0.067 | 0.567 ± 0.082 |
| VGGT + NeRF | 0.351 ± 0.112 | 15.78 ± 1.27 | 0.328 ± 0.066 | 0.706 ± 0.096 |
| VGGT + 3DGS | 0.291 ± 0.152 | 14.78 ± 1.98 | 0.298 ± 0.070 | 0.568 ± 0.082 |
<!-- END GENERATED TABLE_FULL -->

Mean DreamSim favors Nerfacto under WRIVA calibration (0.359 versus 0.403), while Splatfacto has lower mean DreamSim under COLMAP (0.276 versus 0.334) and VGGT (0.291 versus 0.351). At full budget, the paired renderer contrasts are +0.044, −0.059, and −0.060, respectively. The COLMAP-versus-WRIVA difference between renderer contrasts is −0.103; this is a descriptive pipeline contrast subject to the controls above.

The primary metric also disagrees with other summaries. With WRIVA calibration, Splatfacto has lower LPIPS (0.554 versus 0.718) while Nerfacto has lower DreamSim. VGGT + Nerfacto has the highest mean PSNR in Table 1 (15.78 dB), whereas COLMAP + Splatfacto has the lowest mean DreamSim. These differences motivate reporting complementary metrics and inspecting matched views. They do not establish which metric is correct for human observers.

## 4.2 Nested training budgets

**Table 2.** DreamSim, mean ± across-view standard deviation, on the same ten target images at every budget. Subsets truncate the training trajectory as described in Section 3.2.

<!-- BEGIN GENERATED TABLE_LADDER -->
| Pipeline | 100% | 90% | 75% |
|---|---|---|---|
| WRIVA + NeRF | 0.359 ± 0.122 | 0.407 ± 0.169 | 0.404 ± 0.163 |
| WRIVA + 3DGS | 0.403 ± 0.174 | 0.416 ± 0.204 | 0.383 ± 0.215 |
| COLMAP + NeRF | 0.334 ± 0.088 | 0.333 ± 0.095 | 0.336 ± 0.098 |
| COLMAP + 3DGS | 0.276 ± 0.102 | 0.296 ± 0.093 | 0.330 ± 0.115 |
| VGGT + NeRF | 0.351 ± 0.112 | 0.358 ± 0.142 | 0.356 ± 0.165 |
| VGGT + 3DGS | 0.291 ± 0.152 | 0.314 ± 0.161 | 0.300 ± 0.129 |
<!-- END GENERATED TABLE_LADDER -->

COLMAP + Splatfacto increases from 0.276 to 0.296 to 0.330 as the training pool shrinks. Other rows are nonmonotonic: WRIVA + Splatfacto changes from 0.403 to 0.416 to 0.383, and VGGT + Splatfacto from 0.291 to 0.314 to 0.300. At 75%, the mean WRIVA renderer contrast changes sign to −0.020, but Splatfacto has lower DreamSim on only five of ten views. Mean ordering alone therefore obscures substantial target dependence.

The nonmonotonic rows do not demonstrate that less capture improves reconstruction in general. Training support, calibration estimates, registration success, and optimization all vary; the present experiment has no repeated seeds. The patterns identify specific cases for controlled follow-up.

![Descriptive renderer contrasts across nested training budgets. Negative values indicate lower mean DreamSim for Splatfacto. Lines connect three separate single-seed runs, not a fitted response. Configurations remain unmatched as detailed in Section 3.4.](figures/renderer_contrasts.png)

## 4.3 Calibration disagreement and rendering quality

Existing `t02` pose analysis aligns camera centers to WRIVA using a Sim(3) transform. At 100%, COLMAP has median translation disagreement 0.417 m and median rotation disagreement 0.580°, over 99 matched cameras; VGGT has 0.133 m and 0.541°, over 100 cameras. These are disagreements with an exported dataset reference, not independently measured absolute errors.

Despite lower median VGGT pose disagreement, COLMAP + Splatfacto has lower mean DreamSim than VGGT + Splatfacto in Table 1. The summaries concern different units—nearly all camera estimates versus ten rendered targets—and do not isolate intrinsics, spatial error structure, or renderer optimization. This observation supports reporting pose and rendering measurements separately. It is not evidence that camera accuracy is irrelevant.

# 5. A taxonomy of observable failures

The qualitative contribution is an operational description of failure appearance attached to exact result artifacts. Labels describe what is visible. They do not infer a unique physical cause from an RGB rendering, and they are not exclusive to a renderer family.

| Label | Observable criterion | Boundary of interpretation |
|---|---|---|
| `blur` | Edges and texture become diffuse; text or small structure loses legibility. | Separate global softness from an isolated moving object. |
| `floaters` | Local shards, streaks, or apparent structure intrude over regions without corresponding reference content. | RGB evidence identifies a visual symptom; off-surface 3D geometry requires depth/scene inspection. |
| `opacity_artifacts` | Extended haze or continuous obscuration rather than discrete fragments. | May co-occur with blur or streaking. |
| `dynamic_ghost` | A transient object is smeared, duplicated, displaced, or missing relative to the reference. | A static-scene model cannot necessarily reproduce the target's transient state. |
| `specular_glass` | Reflection or glazing appearance is visibly inconsistent with the reference. | Do not infer erroneous geometry from reflection mismatch alone. |
| `foreground_hard` | Failure is concentrated in a structured foreground/facade region. | Region descriptor, not a causal explanation. |
| `sky_ground` | Failure concentrates in sky, horizon, or ground. | Location tag used alongside the appearance label. |
| `edge_depth` | Severe warping or collapse occurs toward image boundaries. | RGB alone does not establish a depth or calibration cause. |

For a freshly checked example, we inspect `image_000095` at nested 100% in all six cells, using composites identified through each metric file's `dreamsim_source`. All three Nerfacto predictions soften scene detail and fail to reproduce the pedestrian at the reference location. The WRIVA prediction smears the person into dark structure across the vehicle. The COLMAP/VGGT predictions also distort the vehicle and foreground while retaining parts of the facade.

Splatfacto shows a different appearance on this target. WRIVA has large bright foreground intrusions and elongated colored streaks. COLMAP preserves more facade and vehicle detail but displaces the person and contains fine fragmented structure around the ground and foliage. VGGT combines recognizable scene content with a conspicuous repeated or misplaced vehicle-like region in the lower right. These observations support a matched-view distinction between diffuse detail loss and localized misplaced structure in this example; they do not establish failure frequencies across scenes.

The new observation manifest records image stem, protocol, source metric file, checkpoint, composite path, metrics, and exploratory labels. Inspection was performed by the drafting assistant, without blinded human raters or agreement measurement. Historical taxonomy rows are excluded as quantitative support because 19 entries labeled `nested_100` disagree numerically with the corrected result files.

For the final taxonomy study, annotate a prespecified sample of targets spanning all six cells and budgets, include successful cases, and separate held-out from reconstruction protocols. Use shared crops and a fixed scale. Report per-tag counts with denominators, severity anchors, and agreement between independent raters. Treat aggregate-metric-ranked examples as diagnostic selections, not an unbiased sample of artifact prevalence.

# 6. Separate protocol analyses

## 6.1 Contiguous versus interleaved holdout

The interleaved protocol assigns different target identities from the contiguous-tail master split. It tests a different placement of withheld views and is retained as a separate ablation. Its aggregate metrics must not be subtracted from Tables 1–2 as a capture-budget effect. Temporal interleaving may provide nearer training observations, but interpolation or extrapolation should be established from camera geometry rather than frame indices alone.

Legacy tables whose names contain `100pct`/`90pct` are not included in the primary factorial results. Their labels and annotation provenance must be reconciled before a numerical topology table is added. The current draft therefore makes no quantitative claim about the size of a topology effect.

## 6.2 Reconstruction and altitude stress

In the `train_incl` protocol, scored validation/test views are included in renderer training. These experiments measure recreation fidelity, rather than generalization to renderer-unseen views. Their actual training counts are 100/92/79 for `t02` and 300/275/237 for `t04`; each count includes the fixed evaluation images. The nominal budgets apply to the underlying non-evaluation pool, so the labels are not percentages of these totals.

At `t04`, COLMAP results score 11 of 30 designated test views at every budget, compared with 30/30 for WRIVA and VGGT. The missing 19 targets represent a 63.3% coverage shortfall. Low error on the registered subset cannot establish superiority over a pipeline evaluated on the full capture. This is a calibration-coverage observation under reconstruction conditions, not a replicated held-out altitude experiment. Appendix B reports the support alongside its scores.

# 7. Limitations and completion of the controlled study

The current results support a focused pilot. They contain one held-out capture, one training seed, sequentially correlated targets, configuration differences across calibration sources, and target-assisted calibration. Prefix subsets change training geometry together with image count. COLMAP also loses some training views, while `t04` lacks a comparable held-out study. These factors limit causal and cross-scene conclusions.

The controlled core requires a common Nerfacto configuration across all pose sources and a common Splatfacto configuration across all pose sources. Camera refinement should be off in the primary supplied-calibration comparison, or its use should define a separately labeled factorial track. Culling/densification, scene normalization, intrinsics/distortion handling, image preprocessing, initialization, and target-camera conventions require an explicit ledger. Audit that the same ground-truth pixel content is compared after any pose-source-specific undistortion; matching stems alone is insufficient. Keep the existing fixed test split during these corrections.

Additional independent captures and training seeds are needed before formal interaction claims. A spatially balanced nested subset ablation can distinguish image sparsity from prefix truncation. A stricter target-localization track can separate held-out-assisted calibration from renderer generalization. Coverage should always accompany metrics; full-support and common-support results answer different questions. Human annotation is needed to validate the proposed qualitative taxonomy, and model/software hashes are needed to complete perceptual-metric provenance.

# 8. Conclusion

A fixed test set makes training-budget comparisons interpretable, but it does not by itself isolate calibration or rendering representation. The present outdoor pilot exhibits calibration-dependent renderer ordering and different visible failure appearances on a matched target view. Its varying-altitude reconstruction appendix also shows why fidelity on registered targets must be reported with coverage. The benchmark's intended value is a reproducible account of conditional performance and failure, with the remaining controls made explicit.

# Appendix A. Secondary metrics at reduced budgets

The following tables use the same protocol and target identities as Table 1. Values are means; the source CSVs and evidence snapshot also retain all across-view standard deviations.

<!-- BEGIN GENERATED TABLE_REDUCED -->
**90% master training budget.**

| Pipeline | DreamSim ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| WRIVA + NeRF | 0.407 | 14.49 | 0.301 | 0.755 |
| WRIVA + 3DGS | 0.416 | 13.72 | 0.285 | 0.590 |
| COLMAP + NeRF | 0.333 | 14.83 | 0.335 | 0.720 |
| COLMAP + 3DGS | 0.296 | 14.14 | 0.297 | 0.575 |
| VGGT + NeRF | 0.358 | 15.09 | 0.324 | 0.715 |
| VGGT + 3DGS | 0.314 | 14.14 | 0.274 | 0.601 |

**75% master training budget.**

| Pipeline | DreamSim ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| WRIVA + NeRF | 0.404 | 14.45 | 0.297 | 0.751 |
| WRIVA + 3DGS | 0.383 | 13.79 | 0.277 | 0.554 |
| COLMAP + NeRF | 0.336 | 15.18 | 0.345 | 0.682 |
| COLMAP + 3DGS | 0.330 | 14.32 | 0.295 | 0.586 |
| VGGT + NeRF | 0.356 | 14.92 | 0.307 | 0.710 |
| VGGT + 3DGS | 0.300 | 14.41 | 0.273 | 0.586 |
<!-- END GENERATED TABLE_REDUCED -->

# Appendix B. Varying-altitude recreation: conditional fidelity and coverage

**Reconstruction protocol only.** Scored images also occur in renderer training. “Scored/designated” reports evaluation support. COLMAP scores are conditional on successful registration and should not be ranked against full-support means. These are existing pipeline results with the configuration caveats above.

<!-- BEGIN GENERATED TABLE_ALTITUDE -->
| Budget | Pipeline | Scored/designated | DreamSim ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|
| 100% | WRIVA + NeRF | 30/30 | 0.596 | 14.45 | 0.376 | 0.811 |
| 100% | WRIVA + 3DGS | 30/30 | 0.217 | 22.80 | 0.649 | 0.502 |
| 100% | COLMAP + NeRF | 11/30 | 0.326 | 16.23 | 0.421 | 0.686 |
| 100% | COLMAP + 3DGS | 11/30 | 0.067 | 23.09 | 0.688 | 0.379 |
| 100% | VGGT + NeRF | 30/30 | 0.687 | 12.83 | 0.345 | 0.844 |
| 100% | VGGT + 3DGS | 30/30 | 0.401 | 19.42 | 0.537 | 0.669 |
| 90% | WRIVA + NeRF | 30/30 | 0.615 | 13.19 | 0.347 | 0.835 |
| 90% | WRIVA + 3DGS | 30/30 | 0.220 | 22.73 | 0.652 | 0.499 |
| 90% | COLMAP + NeRF | 11/30 | 0.376 | 15.61 | 0.425 | 0.691 |
| 90% | COLMAP + 3DGS | 11/30 | 0.056 | 23.07 | 0.701 | 0.356 |
| 90% | VGGT + NeRF | 30/30 | 0.667 | 12.38 | 0.351 | 0.843 |
| 90% | VGGT + 3DGS | 30/30 | 0.244 | 20.63 | 0.584 | 0.577 |
| 75% | WRIVA + NeRF | 30/30 | 0.598 | 14.20 | 0.360 | 0.802 |
| 75% | WRIVA + 3DGS | 30/30 | 0.184 | 22.73 | 0.673 | 0.461 |
| 75% | COLMAP + NeRF | 11/30 | 0.387 | 15.19 | 0.410 | 0.709 |
| 75% | COLMAP + 3DGS | 11/30 | 0.033 | 24.86 | 0.749 | 0.302 |
| 75% | VGGT + NeRF | 30/30 | 0.684 | 12.94 | 0.336 | 0.840 |
| 75% | VGGT + 3DGS | 30/30 | 0.374 | 19.08 | 0.552 | 0.639 |
<!-- END GENERATED TABLE_ALTITUDE -->

# Appendix C. FSGR extension

FSGR changes optimization using VGGT-derived features while retaining WRIVA calibration. It does not constitute a fourth pose source or a seventh factorial cell. Any FSGR result belongs in a separate matched-baseline extension, with its own protocol and checkpoint provenance. This draft makes no numerical FSGR claim.

# Data and reproducibility statement

The experiment code and result CSVs are in this repository. `papers/paper1/audit_evidence.py` checks split disjointness/nesting, identical validation/test transforms, per-run test support, aggregate means and population standard deviations, and saved configuration identities. The snapshot covers 54 result files: 18 core held-out runs and 36 supplementary reconstruction runs. Raw artifact paths and SHA-256 hashes are in `evidence_audit.json`. Qualitative images remain at their existing external locations; no WRIVA reference images are copied into this paper directory. Public release of imagery follows the dataset's access and redistribution terms.

References are linked at the relevant claims. A companion `references.bib` supplies bibliographic metadata for manuscript conversion.
