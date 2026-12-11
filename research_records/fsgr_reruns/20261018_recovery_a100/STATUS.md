# FSGR recovery and completed results — 2026-10-18

## Latest verification — all six final metric sets available

The recovery is complete. Slurm accounting confirms **21534239–21534245 all
COMPLETED with exit code 0:0**, under `ml_at_uva`. A3/A4 each finished all
30,000 training steps and their evaluations succeeded. No FSGR jobs remain
in the user's queue. The earlier failed attempts below are historical.

| Variant | PSNR ↑ | DreamSim ↓ |
|---|---:|---:|
| Splatfacto | 24.5631 | **0.0539** |
| Disabled-feature FSGR control | 24.0044 | 0.0998 |
| A1 normalized saliency L1 | 24.2518 | 0.0724 |
| A2 saliency densification | 23.9445 | 0.1715 |
| A3 VGGT perceptual | 13.6519 | 0.8056 |
| A4 full FSGR | 13.5437 | 0.7789 |

These are completed but severely degraded A3/A4 models, not failed metric
jobs. The GPU preflight confirmed nonzero input gradients and frozen VGGT
weights. Training TensorBoard logs also show poor PSNR before checkpoint
loading, and the final renders lose scene structure. This rules out a problem
confined to the final checkpoint evaluation as an explanation of the collapse.

The training stdout records transient Gaussian counts before pruning of
**29,600,724 for A3** and **35,676,943 for A4**. Less frequent TensorBoard
samples after refinement peak at 23,467,748 and 26,781,890. Final counts are
10,604,789 and 13,535,428, versus 3,043,379 for the new Splatfacto run.
Even A3 has saliency densification lambda zero, so the large growth does not
require the explicit saliency threshold modulation. The active perceptual
gradient also enters the projected-mean gradients used by ordinary ADC.
At step zero the already-weighted perceptual loss is about 0.55, versus
about 0.28 for the photometric/SSIM loss. Together these observations suggest
an optimization/density-control interaction; they do not isolate its causal
contribution from the perceptual objective itself.

All **60 saved image pairs** were checked: ground-truth pixels are identical
across variants, saved-PNG PSNR matches recorded PSNR within 0.005 dB, all
checkpoint steps are 29999, and the DreamSim backbone is `open_clip_vitb32`.
The scoring recovery separately reproduced the historical reference exactly.

See [current full results](RESULTS.md), [completion audit](completion_audit.json),
[training diagnostics](training_diagnostics.png), and
[final render comparison](completed_render_comparison.png).

The next useful controlled experiment would reduce/calibrate perceptual
gradient strength and separate photometric ADC statistics from the perceptual
backward pass. No additional experiments were submitted during this check.
The control/Splatfacto discrepancy and the A6000/A100 hardware difference
remain limitations of causal comparisons across these single-seed runs.

## Initial recovery notes (retained below)

Account: **ml_at_uva**. Current snapshot: `20261018_recovery_a100`.

## Valid completed results

The GPU preflight 21505144 passed: actual VGGT input-gradient norm 0.03848,
guide frozen, saliency registration verified, gsplat CUDA backend loaded,
and three full-model training steps passed.

Four 30,000-step training runs completed, and their PSNR/SSIM/LPIPS and saved
GT/pred pairs were preserved. Their DreamSim jobs originally failed because
the old DreamSim environment was missing Python modules, including
typing_extensions. No retraining of these four models was necessary.

Created a separate scoring environment at
`/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery`, inheriting the working
ns2 PyTorch installation and installing DreamSim 0.2.1 and its dependencies
locally. The training ns2 environment and broken historical DreamSim environment
were not modified. Exact scoring packages are in `dreamsim_environment.txt`.

Before publishing recovered scores, scoring job **21534239** rescored the
historical Splatfacto reference. All ten per-view DreamSim values and their
mean matched **exactly**: see [metric_consistency.json](metric_consistency.json).
The scoring recovery completed successfully and produced:

| Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|---|---:|---:|---:|---:|
| Splatfacto | 24.5631 | 0.7885 | 0.2537 | **0.0539** |
| FSGR disabled-feature control | 24.0044 | 0.7553 | 0.2965 | 0.0998 |
| A1 normalized saliency L1 | 24.2518 | 0.7571 | 0.3019 | 0.0724 |
| A2 corrected saliency densification | 23.9445 | 0.7149 | 0.3735 | 0.1715 |

A1 improves on the disabled-feature control but remains behind Splatfacto.
A2 remains worse, despite fixing the coordinate bug. The control/Splatfacto
gap means single-seed differences need caution; it does not establish a
component effect by itself. A0 control's worst view is 095 (DreamSim 0.4186,
versus 0.0096 for Splatfacto). A2's worst views are 096 and 099 (0.5902 and
0.5534, versus 0.1439 and 0.0073 for Splatfacto).

See [RESULTS.md](RESULTS.md) and [per_view_comparison.csv](per_view_comparison.csv).
All values are from the same intended shared test/training views, step 29999,
and DreamSim open_clip_vitb32. Historical checkpoints/scores are preserved.

## Two incomplete training runs

A3 failed around step 6200 and A4 around step 4600 when gsplat split Gaussians
and exhausted the 48 GB A6000's memory. They had already reached roughly
23.2 million and 24.5 million Gaussians; the completed variants had roughly
3–4 million. The failed checkpoints are preserved at steps 6000 and 4000.
No final 30,000-step perceptual/full-FSGR score exists yet.

The count increase is an important new observation: once the perceptual
gradient actually works, it also contributes to the projected gradients that
drive densification. These runs suggest a strong interaction between the
perceptual objective and density control. We have not changed the Gaussian
budget, grow thresholds, beta, losses, resolution, or view split to hide it.

The memory change clears Gaussian parameter gradients in Nerfstudio's
AFTER_TRAIN_ITERATION callback, after optimizer updates and gradient logging.
It leaves the rasterizer's separate projected-mean gradients intact for
densification. This frees consumed gradient buffers before gsplat's large
parameter/Adam copies. Targeted tests verify optimizer results and projected
gradients are preserved. Both installed/repository FSGR copies were updated.

The two unfinished variants are restarted from step zero on **80 GB A100s**.
This preserves the configured optimizer schedule and avoids ambiguity in
checkpoint resumption: the installed Nerfstudio interprets max iterations as
additional iterations on resume and replaces Gaussian Parameter objects when
loading. No failed-checkpoint continuation is being silently presented as an
uninterrupted run. The GPU model change is recorded; cross-GPU numerical
differences remain possible.

## Recovery jobs

| Stage | Job ID | State at initial check |
|---|---:|---|
| Recover historical-reference and four completed DreamSim scores | 21534239 | completed |
| A100 GPU preflight | 21534240 | pending |
| A3 train / evaluate | 21534241 / 21534242 | waiting on dependencies |
| A4 train / evaluate | 21534243 / 21534244 | waiting on dependencies |
| Final combined results | 21534245 | waiting on evaluations |

The new preflight verifies the A100 renderer/guide and full-model training.
The final summary combines the four preserved completed runs with the two
newly trained variants only when their final metrics are available. Existing
submit wrappers forward to the recovery submitter and reuse accepted IDs.
No completed model was cancelled or retrained. No unrelated jobs were touched.

Additional validation: the new memory callback and frozen-guide path tests passed; a fixed-input test also confirms that disabling FSGR features reproduces the stock photometric loss and rendered-RGB gradient. Three model-path tests and two submission tests passed. This does not establish end-to-end seed reproducibility; the measured control/Splatfacto gap remains an open issue. The A100 preflight is currently waiting for resources.
