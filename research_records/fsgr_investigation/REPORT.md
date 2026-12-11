# FSGR DreamSim investigation — 2026-10-17

This records the initial, pre-fix investigation. The implementation was subsequently
corrected and a Slurm rerun prepared; see the [rerun status](../fsgr_reruns/20261017_corrected/STATUS.md).
The saved `audit.json` retains the original measurements. Linked source files now
contain the fixes, so the descriptions below refer to their pre-fix behavior.

The current implementation has two confirmed bugs: the VGGT perceptual branch cannot backpropagate to the render, and densification samples saliency in the wrong coordinate system. The existing results therefore do not establish how a correctly implemented full FSGR performs. They show a photometric/saliency variant with broken spatial guidance and a logged but gradient-free perceptual term.

Train/test view overlap is intentional and is accepted throughout this investigation.

## What the results actually show

Audited pack: `/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100_train_incl`.
All five main variants use checkpoint step 29999, the same ten evaluated stems, and DreamSim `open_clip_vitb32`.

| Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Final Gaussians |
|---|---:|---:|---:|---:|---:|
| A0 Splatfacto | 23.561 | 0.755 | 0.293 | 0.1021 | 2,940,729 |
| A1 saliency L1 | 23.239 | 0.712 | 0.362 | 0.1300 | 2,719,600 |
| A2 saliency densification | 23.732 | 0.723 | 0.362 | 0.1615 | 3,420,046 |
| A3 perceptual | 23.649 | 0.734 | 0.328 | 0.1219 | 3,092,940 |
| A4 full | 23.882 | 0.672 | 0.429 | 0.2008 | 3,439,824 |

Full FSGR has a small average PSNR gain but substantial structural and perceptual regressions. This is visible image degradation, not merely a disagreement specific to DreamSim.

Four views account for **92.6% of full FSGR's summed DreamSim distance**:

| Stem suffix | Splatfacto DreamSim | Full FSGR DreamSim | Difference |
|---|---:|---:|---:|
| 094 | 0.0444 | 0.4364 | +0.3919 |
| 095 | 0.2888 | 0.5090 | +0.2202 |
| 096 | 0.1480 | 0.4926 | +0.3446 |
| 099 | 0.0079 | 0.4220 | +0.4141 |

The other six views average **0.0247** for FSGR versus **0.0886** for Splatfacto. Full FSGR improves six of the ten views, but its four failures outweigh those gains. It is not uniformly worse. Splatfacto also has a severe failure on 093 (0.3252), which FSGR improves to 0.0226.

The bad FSGR renders contain large blurred regions, erased cars, missing path/parking boundaries, and lost facade detail. See [comparison.png](comparison.png), showing 094 and 099 with GT, Splatfacto, and FSGR.

## 1. Confirmed: the perceptual loss has no gradient

[`vggt_backbone.py:92`](../../fsgr/fsgr/vggt_backbone.py#L92) decorates `vggt_aggregate` with `@torch.no_grad()`. [`model.py:273`](../../fsgr/fsgr/model.py#L273) calls this function on the rendered image to compute perceptual tokens. Freezing VGGT parameters is appropriate, but disabling autograd across its forward also removes the derivative with respect to its input image.

A CPU probe using a frozen differentiable stand-in through the production wrapper confirms:

- Render-side tokens have `requires_grad=False`.
- The perceptual loss has `requires_grad=False`.
- Calling the same frozen model directly gives a nonzero input-image gradient.
- Changing beta between 0, 0.1, and 0.2 gives exactly identical render-image gradients when the wrapped perceptual term is added to an otherwise fixed loss.

The training events make this particularly misleading: A4 logs a perceptual term of 0.5489 at step 0 and 0.0149 at step 29990. That decrease does **not** show that this term trained the model; the photometric optimization changes the rendered image, which changes the detached scalar.

Consequences: A3 does not test perceptual optimization, and the beta sweep cannot be interpreted as evidence about perceptual gradient strength. Differences between separately trained runs do not overturn this exact derivative result; their source needs a controlled reproducibility experiment. We have not established why A3 and A0 diverge numerically.

The existing loss tests create independent token tensors with gradients already enabled. They never differentiate from rendered RGB through the production VGGT wrapper, so they miss this bug.

## 2. Confirmed: saliency densification is spatially misregistered

The feature cache is 518×518. The training images are 1008×756 after the configured downscale factor of four. Splatfacto's additional training-resolution schedule uses approximately 252×189 initially, then 504×378, then 1008×756.

[`feature_steered_strategy.py:71`](../../fsgr/fsgr/feature_steered_strategy.py#L71) replaces the supplied render width/height with the cache dimensions, but does not transform the Gaussian's projected pixel coordinates. Thus a render pixel `(800, 600)` is treated as outside the 518×518 cache even though it is inside the training image.

With a synthetic cache containing ones everywhere, the production function returns:

| Render pixel at 1008×756 | Expected saliency | Actual saliency |
|---|---:|---:|
| (100, 100) | 1 | 1 |
| (504, 378) | 1 | 1 |
| (800, 600) | 1 | 0 |
| (1007, 755) | 1 | 0 |

Only roughly **35.2% of the final render's area**, in its upper-left corner, is eligible for nonzero saliency guidance. Even there, features are sampled from the wrong image locations. At the earlier resolutions the coordinates usually remain inside the cache, but cover only a partial, incorrectly registered portion of it. The effective guidance changes with the resolution schedule.

The L1 loss separately resizes saliency to the image dimensions, so its spatial alignment does not share this particular bug. A4 therefore combines two inconsistent spatial guidance paths. The existing sampler test uses matching 8×8 render/cache dimensions and cannot catch this problem.

This proves incorrect guidance. It does not quantify how much of the DreamSim regression it causes; a corrected rerun is required.

## 3. Confirmed: saliency weighting also changes overall loss balance

[`losses.py:58`](../../fsgr/fsgr/losses.py#L58) computes `mean(abs_error * (1 + lambda * saliency))` without normalizing the weights. Across all 100 cached images, mean saliency averages **0.6815** (per-image means range 0.5827–0.7540).

At lambda=1 the average L1 multiplier is consequently about **1.68**. The SSIM coefficient remains 0.2. Beyond prioritizing some pixels, this changes the balance between L1 and SSIM and changes the image-plane gradients used for densification. The exact loss amplification depends on where image errors occur; 1.68 is the average weight, not a measured universal loss ratio.

Thus A1 is not a clean test of redistribution of a fixed photometric budget. A4 also couples increased photometric gradient magnitude with lower densification thresholds. Its larger Gaussian count does not guarantee better detail.

The saliency itself is min-max-normalized late-token activation magnitude. It is not extracted attention weights. Structural features and an attention proxy are cached but are not consumed by the production loss/strategy. The implemented guidance is narrower than a multi-scale feature/attention description suggests.

## Other evidence and limits

- **Metric pairing looks sound for these runs.** Every evaluated FSGR GT half matches its baseline GT half pixel for pixel. PSNR recomputed from saved 8-bit pairs agrees with recorded PSNR to within 0.005 dB. DreamSim model type, stems, and checkpoint steps match. This does not constitute a new DreamSim inference run.
- **Saved configurations are matched.** A0 and A4 differ only in method/target/output identifiers and added FSGR fields. Common datamanager, optimizer, camera, resolution, and rendering settings match. Camera optimization and bilateral grids are off.
- **Initialization is fragile.** Logs explicitly say no point cloud was found; these models start with 50,000 random points. Scale regularization is off. The installed gsplat strategy stops its grow/prune processing at step 15000, leaving the second half of optimization without those operations. Final maximum Gaussian scale is 5.06 for A0, 25.83 for A2, and 13.41 for A4. These findings warrant checking foreground floaters and projected footprints in the failed views. They do not prove that large Gaussians cause those failures: A4 actually has fewer Gaussians above scale 0.5 than A0, so a count alone is insufficient.
- **The sweep is not a rescue.** Dense DreamSim is 0.2084/0.1592 for beta 0.05/0.2, 0.2097/0.2558 for densification lambda 1/4, and 0.1634/0.1978 for saliency lambda 0.5/2. None beats A0. Beta is disconnected from image gradients, and the other sweeps still contain the spatial bug, so these do not select corrected-model hyperparameters.
- **Weight loading can silently become random.** If `VGGT.from_pretrained` raises and the checkpoint argument is a nonexistent local file or hub name, the loader returns a freshly initialized frozen model. This is a confirmed fallback bug, but precompute logs show successful pretrained loading here; it is not established as the cause of these results.
- **Two code copies exist.** The installed ns2 editable mapping points to `~/nerf/fsgr/fsgr`, while the job scripts live in `~/nerf/github/jhapl-nerf`. Both copies have the two primary bugs. No immutable source snapshot was stored with these runs, so source-level conclusions describe the inspected implementation, supported by saved logs/configs, rather than a cryptographically verified historical checkout.

## Repair and experiment order

1. Restore input gradients through VGGT while keeping its weights frozen. Apply `no_grad` only to GT precomputation. Add a test that differentiates the perceptual term alone all the way to rendered RGB, plus a beta-dependent gradient test.
2. Normalize projected coordinates using the render dimensions, or resize saliency to the actual render dimensions before sampling. Add mismatched-resolution tests at each training scale and verify landmarks on a real guide overlay.
3. Add an FSGR control with every feature knob disabled. Compare it against Splatfacto from identical Gaussian initialization and camera order, starting with one-step gradient parity and then repeated runs. Investigate the existing A3/A0 divergence instead of treating it as a perceptual effect.
4. Separate spatial weighting from global L1 scaling, for example by normalizing weights to unit mean and running that as an explicitly changed objective. Inspect photometric/perceptual gradient norms before reusing beta=0.1 now that its gradient would actually exist. Match GT/render preprocessing and validate cached checkpoint/layer provenance.
5. Rerun A0/control and isolated corrected components on the **same intended reconstruction views**, with multiple seeds and per-view reporting. Track the four failures, projected Gaussian footprints, opacity/depth, and development over checkpoints. Test point-cloud initialization or continued pruning/scale constraints separately if those diagnostics implicate geometry. Choose improvements by DreamSim plus structural/detail recovery, not average PSNR alone.

Fixing these bugs is necessary to evaluate FSGR as intended; it is not a guarantee of beating Splatfacto. The implemented late-VGGT cosine/raw-L2 objective also differs from the evaluated DreamSim representation, so success must be measured after the implementation is working.

## Reproduction and artifacts

Only investigation artifacts were added; training code and existing outputs were not changed. No GPU retraining or DreamSim inference was run. Existing FSGR tests: **35 passed**.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/qzf7nj/.conda/envs/ns2/bin/python \
  local_artifacts/fsgr_investigation/audit_fsgr.py --checkpoints
```

- [audit_fsgr.py](audit_fsgr.py): CPU audit, production-wrapper gradient probes, real image-pair checks, cache statistics, config differences, TensorBoard scalar summaries, optional mmap checkpoint inspection.
- [audit.json](audit.json): machine-readable evidence and source paths.
- [per_view.csv](per_view.csv): all 50 variant/view metric comparisons and GT/pixel checks.
- [comparison.png](comparison.png): selected observed failures, with matching baseline and ground truth.
