---
title: "Registration-Induced Selection in Novel View Synthesis — Supplementary Material"
geometry: margin=0.85in
fontsize: 11pt
---

## S1. End-to-end benchmark context

The original 216-fit outdoor benchmark crosses WRIVA reference cameras, COLMAP and VGGT with Nerfacto and Splatfacto on two trajectories from the same WRIVA site. It uses three spatial support budgets, recreation and renderer holdout, and three optimization seeds. All final fits are on RTX A6000 GPUs. The full-support COLMAP solution exposes 8 of 10 designated renderer-holdout targets on t02 and 3 of 30 on t04. WRIVA and VGGT provide scoring poses for all designated targets on both captures. End-to-end conditional image fidelity and registration completeness are reported separately because the available target sets differ. The original summary data are in `evidence/inputs/end_to_end_216_aggregates.csv`.

At full t04 support COLMAP returns components of 47, 26 and 11 cameras. Six scoring cameras register across those components, of which three are in the largest retained component. Providing reference intrinsics, re-verifying raw match candidates, and rerunning exhaustive matching under fixed intrinsics preserves the largest component's three scoring cameras. The causal intervention in the main text concerns which training images enter the renderer. The separate registration audit shows that the omitted targets can reflect fragmentation rather than the evaluation code dropping predictions.

## S2. Additional rendering controls

On t04, a geometry-distributed subset of 44 reference-calibrated training images falls inside the uniform-draw DreamSim range at seed 42 for both renderers. This condition controls the training count and provides a separate sampling reference. The main comparison uses the three uniform draws and includes all draws at every available optimizer seed.

The archived t04 COLMAP and VGGT models can be rerendered at reference-pose scoring cameras, including cameras unavailable from COLMAP. Such evaluation holds the checkpoint fixed. The estimated-to-reference query comparison uses three matched targets for COLMAP and 30 for VGGT. These archived model comparisons combine differences in training support, calibration and alignment, so they cannot estimate mitigation of the training-support bottleneck. The matched/full-support VGGT training intervention remains open.

## S3. Capture screening

Technical eligibility required at least 15 retained training images, five omitted training images, and eight reference scoring views. The protocol used all qualifying Princeton365 sequences from the six in the NVS benchmark. Three had complete training registration and were excluded. NAVI's metadata prefilter considered 324 multiview captures. Of these, 65 met the minimum of 20 training and eight held-out reference images. Thirteen representative captures from distinct object identities were run through technical screening. Five had fewer than 15 retained views and eight had fewer than five omitted views. Every technical-screen row is included in `evidence/technical_screen.csv`. Rendering performance was unavailable when the technical screen selected the Princeton365 cohort.

## S4. Metric exports and audit

`evidence/paired_summary.csv` reports per-contrast mean, median, strictly improved targets, ties, target count, and fraction improved for all four metrics. `evidence/per_target_deltas.csv` contains the signed paired values. For target geometry and coverage analysis, `evidence/camera_geometry.csv` gives per-arm match density and camera distances and `evidence/distance_stratification.csv` gives the exploratory distance partitions for Princeton365. The score export retains the full per-target inputs for both renderers and all primary conditions. All metric estimates are within-capture summaries.

To regenerate all score summaries, run `python evidence/summarize.py` from the bundle root. The script verifies paired means and direction counts against both original collectors and checks all 144 primary metric comparisons. The exported per-target scores reproduce the paper's statistical summaries on a local machine. Rerunning the underlying training also needs the original imagery, prepared calibrations, and software environment.

## S5. Qualitative rendering comparisons

**Nerfacto at seed 42.** All predictions in each row use the same reference query. Numbers are per-target DreamSim, with lower values indicating greater perceptual similarity. The rows show the upper-quartile t04 support gain in R2, a median qualifying pose gain on sequence 131, the farthest retained-support target on sequence 98, and the weakest R2 support result on sequence 98. The examples were selected after scoring.

| Capture | Scoring image | Comparison | A | B | R2 | C |
|---|---|---|---:|---:|---:|---:|
| WRIVA t04 | image_000201 | Support gain | 0.754 | 0.772 | 0.581 | 0.755 |
| Princeton365 131 | frame_000470 | Pose gain | 0.732 | 0.065 | 0.067 | 0.052 |
| Princeton365 98 | frame_003160 | Farthest target | 0.645 | 0.653 | 0.138 | 0.140 |
| Princeton365 98 | frame_002250 | Support worsens | 0.492 | 0.260 | 0.328 | 0.327 |

The image ledger in `evidence/qualitative_samples.csv` identifies each target and the original ground-truth and prediction hashes. The published panel shows the original scored outputs resized for display. Reference frames are from WRIVA Public Data [8] and Princeton365 [9]. WRIVA Public Data is available under CC BY 4.0. Princeton365 uses the BSD 3-Clause license. The repository includes the notices and panel script.

![**Reference queries and actual Nerfacto renders.** Rows show an upper-quartile t04 gain under random support, a sequence 131 gain after pose replacement, the farthest sequence 98 target, and a sequence 98 target harmed by replacing support. Numbers are per-target DreamSim.](../figures/qualitative_renderings.png){width=100%}

![**Camera coverage and per-target DreamSim on sequence 98.** The same target colors appear in both panels. The camera map is a principal-axis projection, and the effect plot uses the original three-dimensional distances. Positive changes favor random draw R2. This example was selected after scoring.](../figures/princeton98_target_coverage.png){width=100%}

## S6. Coordinate conventions and pose disagreement

For all Princeton365 retained training identities, we independently reconstruct the camera center as minus the transpose of the world-to-camera rotation times its translation, and convert the rotation to camera-to-world using the OpenCV-to-OpenGL camera-axis flip. A forward-ray round trip confirms that negative renderer camera z maps to positive COLMAP camera z. Both estimated and reference reconstructions originate in COLMAP format. We reproduce the saved reference normalization, the positive-scale proper similarity applied to estimated centers, and the rotation-only action of that similarity on camera orientations. The resulting poses agree with the manifests and on-disk transforms. Scoring cameras are identical between A and B.

For sensitivity, we refit the global rotation using all retained training orientations, then refit scale and translation to the retained centers with that rotation held fixed. Sequence 98 shows low disagreement under this rotation fit and low disagreement between adjacent relative rotations, which are invariant to a common rotation. Its median center residual increases. Sequence 131 also shows reduced disagreement under the orientation fit, with residual rotation variation. These checks show that the archived rotation angles partly reflect the fit used to join coordinate frames. The primary pose contrasts apply to the archived center-aligned arm. We additionally render each existing A checkpoint at queries mapped through the orientation-based fit. For each capture we estimate rotation from paired training orientations, fit scale and translation to training centers with that rotation fixed, then apply the inverse similarity to the reference query cameras in the A checkpoint’s world frame. Training cameras, model weights, target identities, target pixels and query intrinsics stay fixed. The results table reports archived A, remapped A and trained reference-pose B side by side.

![**Princeton365 pose audit.** Top, the archived estimated poses (rust) and reference poses (blue), with a uniformly spaced subset of training frusta projected onto the reference camera center plane. Bottom, distributions of rotation disagreement under the archived center fit and the orientation-based fit.](../figures/pose_audit.png){width=100%}

![**Matched-count camera geometry across captures.** Colors identify the training images used by retained support and by random draw R2. Gray markers indicate other planned training images and open markers indicate scoring cameras. Rows share the same projection within each capture.](../figures/support_geometry.png){width=100%}

## S7. Training configuration

Both renderers use NVIDIA RTX A6000 GPUs, 30,000 optimizer updates, fixed scoring at step 29,999, black background, canonical image intrinsics, disabled camera optimization, unit renderer-side scale and no additional normalization. Splatfacto uses 50,000 randomly initialized Gaussians at scale 3 with an isolated seeded RNG and no imported SfM point cloud. Its refinement begins after 500 steps and runs every 100 steps, with splitting ending at 15,000 steps. Nerfacto uses the native tiny-cuda-nn backend. The complete serialized optimizer, scheduler, sampler, architecture, and initialization settings are in `evidence/config/nerfacto.yaml` and `evidence/config/splatfacto.yaml`. The input/output path placeholders replace site-specific paths. Environment records include Nerfstudio 1.1.5, PyTorch 2.6.0+cu124, gsplat 1.4.0, tiny-cuda-nn 2.0, and TorchMetrics 1.9.0. PSNR and SSIM use unit data range, LPIPS uses AlexNet, and DreamSim 0.2.1 uses OpenCLIP ViT-B/32 on the losslessly stored quantized RGB pairs.

## S8. Source image notices

WRIVA Public Data is credited to Myron Brown and Michael Chan, IEEE DataPort, 2024, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset DOI](https://doi.org/10.21227/cjk5-gf33). Princeton365 is credited to Kayan et al., ICCV 2025, © Princeton Vision & Learning Lab. See the [dataset](https://huggingface.co/datasets/p365/princeton365) and [BSD 3-Clause notice](https://github.com/princeton-vl/Princeton365/blob/main/LICENSE). Reference frames are undistorted and resized for display.
