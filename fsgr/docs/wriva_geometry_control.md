# WRIVA geometric-prior control

The locked magnitude-rank continuation did not replicate its t02 seed42 dense gain on t04 or a genuinely retrained t02 seed43. Its missing-view effects also failed the unchanged per-view gate. The original FSGR improvement/generalization-boundary claim therefore remains unestablished.

Matched interpolated RGB/depth/opacity tours retain foreground streaks and floaters under the tested 2D guide maps. Those views have no ground-truth geometry and are diagnostic only. They motivate a separate geometric-prior control, rather than a claim of geometric improvement from an image metric.

## Method and attribution

[DNGaussian](https://arxiv.org/abs/2403.06912) motivates global/local depth regularization; [VGGS](https://ojs.aaai.org/index.php/AAAI/article/view/38074) motivates multi-view VGGT geometric priors. This implementation uses confidence masks, expected rendered depth and robust normalized discrepancies. It does not implement DNGaussian's hard/soft renderer or neural color renderer, or VGGS's anchor-refinement algorithm. It is an inspired control, not a reproduction or novelty claim.

The frozen teacher sees training images only. Three spatially separated training cameras anchor a shared context, with at most five additional training images per group. Camera-head baseline ratios supply a positive scale in the supplied WRIVA coordinate frame. The depth head supplies camera-z targets. Square padding is inverted with pixel-center sampling into a 192×256 canonical image grid. The renderer retains the original WRIVA poses and intrinsics.

The two mask policies are kept as separate experiments:

- **Quantile:** finite positive targets within the declared depth bound, retaining confidence scores at or above the per-image 30th percentile. Ties are retained; observed coverage ranges from approximately 70% to 100%.
- **Floor filtered:** the same cutoff additionally excludes confidence exactly at the head's minimum of 1. The raw scores are not calibrated probabilities. Frames with fewer than 100 usable target pixels receive photometric supervision alone.

Raw confidence is saved in the newer cache for auditing. Empty-target handling explicitly skips the geometric term while retaining native photometry. The cache manifest must match both the canonical camera/split JSON and the exact training-frame identities.

## Controlled training

Every arm starts from the same 50,000 Gaussian tensors as the native seed42 reference, checked by parameter hashes. The original native 30,000-update recipe, camera sampling and adaptive density control are retained. The geometric term uses equally weighted global and nonoverlapping 32×32 local normalized depth discrepancies, Smooth L1, and variance floors to keep flat-region gradients finite. It warms up for 1,000 updates and ramps for another 1,000.

The arms are native Splatfacto with expected-depth output enabled, and geometric weights 0.001 or 0.01. The feature-perceptual term, saliency-weighted RGB loss and explicit feature steering of densification are disabled. Extra geometry gradients can still affect native adaptive density control; final primitive counts are reported. The floor-filtered experiment reuses the unchanged native rendering control.

A 2,200-update canary must verify shared initialization, finite Gaussian parameters, actual target use and full guidance strength before full training. Frozen teacher targets remain outside checkpoint state. All large outputs reside on scratch, with review links in the workspace.

## Evaluation and limits

Selection uses canonical validation views only. DreamSim `open_clip_vitb32` remains primary; PSNR, SSIM and LPIPS are also reported. The original advancement policy requires the per-view preservation gate against the native expected-depth control, original native 30k scene and stronger native 33k continuation. Reporting-test views remain unused for selecting the next method.

The completed t02 screen found a mean gain in both protocols only for quantile masking with weight0.001. It still failed the original per-view gate. The subsequent diagnostic replication is an explicit departure from gate-only advancement: it asks whether the mean gain and failures repeat, without upgrading the discovery to a robustness pass. Its weight, mask, schedule and four capture/seed/protocol cases are frozen in `local_artifacts/fsgr_research/DEPTH_CONFIRMATION_DECISION.json` before submission. It retains native depth-output controls and both original native references. All cases are reported without retuning.

This is initially a t02 discovery screen, under both dense reconstruction and held-out protocols. Further claims require fixed-setting captures and fresh initial training seeds. t02 and t04 are captures of the same campus. No outcome, efficiency advantage, calibrated uncertainty, full FSGR architecture improvement or publishable positive result is assumed.

## Gradient-routing control

The dense failures include a severely blurred parking-area view under the larger weight or floor-filtered mask. [DNGaussian, Section3.2](https://arxiv.org/html/2403.06912v1#S3.SS2) describes appearance blur when coarse depth gradients optimize Gaussian shapes and motivates treating shapes separately. This observation suggests a controlled next experiment; it does not prove the cause of our failure.

The routing study fixes the original quantile targets and weight0.001 and compares:

- Coupled expected depth, reused unchanged from the discovery run. Both RGB and depth share projected means, so both influence native density statistics.
- Separate expected depth with all geometric parameters trainable. RGB still uses the native render; the extra depth render retains position, opacity, scale and rotation gradients. Its projected means do not enter the native density strategy.
- The same separate depth render with scale and rotation detached only in the depth branch. All parameters retain ordinary RGB gradients.

The separate-all control distinguishes effects of branch/density-statistic separation from the shape-freezing intervention. Both new branches must improve against the coupled control; shape-freezing attribution additionally requires beating separate-all. Training inputs, expected-depth values, initialization, camera order, native photometry and targets are held fixed. A GPU canary checks forward depth agreement, positive position/opacity gradients, the declared shape-gradient presence or absence, and no contamination of native projected-mean gradients. The complete DNGaussian hard/soft renderer, opacity schedule and neural color renderer are not implemented. This study is not part of the already frozen capture/seed replication.
