# Independent evidence and publishability assessment — 27 October 2026

**The intended 3×2 benchmark is not ready for publication.** The completed evidence is currently a controlled, repeated-seed **Nerfacto-only case study on two captures of one site**. It contains useful findings to develop; it cannot establish calibration × rendering-representation interactions or a NeRF-versus-3DGS failure taxonomy while Splatfacto has no completed production cells.

## What was independently checked

All **90 completed canonical metric files** match their summary SHA-256 values. Every PSNR, SSIM, LPIPS and DreamSim mean and population standard deviation reproduces from the raw per-image values; all metric values are finite, image IDs are unique, saved config hashes match, and DreamSim identifies `open_clip_vitb32` version `0.2.1`. The 15 calibration/budget common-support summaries in `nerfacto_common_support.json` reproduce to a numerical tolerance of 1e-12. See [independent_verification.json](independent_verification.json) for the complete independently recomputed contrasts, including all four metrics and raw source identities.

These checks validate the reported descriptive measurements and provenance. They do not independently establish the correctness of estimated 3D geometry, human preference, or cross-site generalization. The root runtime audit separately identifies missing Ninja as an infrastructure problem in 90 Splatfacto cells. An environment failure is not a rendering-representation failure. The t04 COLMAP validation guard stopped training despite three available scoring cameras; it must not be described as zero target registration or a demonstrated inability to render those three views.

## Results supported by current measurements

DreamSim is lower-is-better. Entries below are means of three seed means, with sample standard deviation across those seeds. The same target cohort is used across all successful budgets, tracks and seeds within each capture: eight of ten designated t02 targets, and all 30 t04 targets for WRIVA/VGGT. t04 COLMAP has no completed rendering result in this snapshot.

| Capture | Calibration | Common targets | Recreation DreamSim | Renderer-held-out DreamSim | Held-out minus recreation |
|---|---|---:|---:|---:|---:|
| t02 | COLMAP | 8/10 | 0.1929 ± 0.0323 | 0.3439 ± 0.0145 | +0.1510 |
| t02 | VGGT | 8/10 | 0.2756 ± 0.0242 | 0.4127 ± 0.0137 | +0.1371 |
| t02 | WRIVA | 8/10 | 0.2401 ± 0.0110 | 0.4209 ± 0.0218 | +0.1808 |
| t04 | VGGT | 30/30 | 0.6924 ± 0.0041 | 0.7140 ± 0.0094 | +0.0216 |
| t04 | WRIVA | 30/30 | 0.4865 ± 0.0160 | 0.5564 ± 0.0129 | +0.0699 |

1. **Camera-output coverage and useful image fidelity are different outcomes.** On t04, VGGT supplies all target cameras yet Nerfacto fidelity is worse than WRIVA by 0.2059 DreamSim in recreation and 0.1576 in renderer holdout. PSNR, SSIM and LPIPS agree with the direction of that difference; this is not merely a disagreement between perceptual metrics. For example, full-budget recreation PSNR is 10.79 dB for VGGT versus 13.80 dB for WRIVA. Call this full *camera-output coverage* for VGGT, rather than claiming it passed a classical SfM registration test. COLMAP's small registered target support is a separate coverage limitation, whose conditional rendering quality still requires the guarded runs to finish.
2. **Recreation and renderer-held-out fidelity differ within a fixed calibration protocol.** The t02 mean DreamSim differences are approximately 0.14–0.18 at full budget; the t04 VGGT difference is only 0.022 while both tracks have poor fidelity. A small fitting/holdout gap can therefore accompany poor reconstruction, rather than demonstrate successful generalization. Do not claim every individual run improves with evaluation-image exposure: t04/VGGT/75%/seed44 has a DreamSim gap of −0.0059.
3. **The apparent best calibration is conditional on the capture and coverage cohort.** COLMAP has the best full-budget t02 Nerfacto DreamSim on the shared eight views, while it lacks most designated t04 target cameras. Its t02 quality ranking is conditional on the shared registered subset; it is not evidence that COLMAP serves the complete capture best.

“Evaluation-image inclusion effect” is the precise interpretation of the track contrast. Recreation adds fixed scoring **and validation** images to renderer fitting: 15 extra images at t02 and 45 at t04. Calibration exposure is shared within each budget, but the renderer's image identities and fitting count both change. This experiment does not isolate pure memorization or target identity at a fixed number of observations. The images, seeds and two captures also do not become independent site replicates.

## Which claims could carry a paper?

The strongest developing contribution is a **coverage-aware diagnosis of when camera estimates lead to a useful scene representation**, supported by exact target matching, repeated seeds, geometry-based budgets, and human-checked failure appearances. The present t04 result is a concrete diagnostic example: full camera-output coverage with poor fitted and held-out fidelity, contrasted with severe COLMAP target-coverage loss. Completing both renderers can establish whether those calibration limitations interact with representation, or whether they dominate both representations similarly. Either outcome is informative if the comparison survives the controls.

The statement “training images render better than held-out images” is expected behavior and is weak novelty by itself. Neither the matrix nor the spatial-support evaluation is a sufficient new contribution. The close primary precedents remain [NVS-HO](https://arxiv.org/abs/2602.05822), [Meza et al.](https://arxiv.org/abs/2603.20428), and [Mind the Gap](https://arxiv.org/abs/2607.01556). Their arXiv records were rechecked on 27 October: NVS-HO v1, Meza v2 (14 October), and Mind the Gap v1 remain current. This record check is not an exhaustive new literature search.

Before making the intended benchmark claim, finish the environment-corrected Splatfacto runs and the t04 COLMAP setup repair; then recompute common-support contrasts using the completed six-cell matrix. Present full designated-target coverage beside conditional image quality. A three-view t04 COLMAP common subset must remain visibly labeled; it cannot substitute for the 30-target WRIVA/VGGT comparison. Verify corrected panels with humans before asserting characteristic artifact frequencies or representation-specific behavior. Additional independent sites would materially strengthen a general outdoor benchmark; if unavailable, finish and accurately frame a one-site diagnostic case study.

The number 216 is the frozen experiment scope, not an arXiv publication threshold. Author metadata remains pending at the author's request. No new approval checklist is needed, and no incomplete measurement should be represented as completed to finish the paper.

## Current human review material

The new review set uses **current canonical Nerfacto results**, not the historical pilot. It shows first/middle/last designated t02 targets `image_000030`, `image_000047`, and `image_000092` at 100% support and seed42. Each panel crosses three calibration sources with recreation/renderer-held-out fitting, all using Nerfacto. The last target explicitly shows two unavailable COLMAP slots. All visible references match at the decoded pixel level; original references/predictions, metric hashes, saved config hashes and checkpoint SHA-256 values are recorded in a separate unblinding manifest. Human rating fields are empty.

Local review page:

`/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/nerfacto_partial_review_20261027/index.html`

Native contact sheets are in its `panels/` directory. The JSON export identifies `canonical_nerfacto_partial_v2`; these ratings must not silently become a six-method Nerfacto/Splatfacto taxonomy study. The selection is diagnostic, not a prevalence sample.
