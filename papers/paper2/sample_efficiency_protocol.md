# Proposed image-efficiency study

Status: hypothesis and experiment specification; not a demonstrated improvement
and not yet submitted as a new training grid. Existing full-pool and historical
results remain reported, including failures.

Research question: can FSGR preserve reconstruction fidelity with fewer captured
training images, even when it does not improve an already strong full-pool fit?
Two distinct outcomes matter:

1. Better held-out quality than plain Splatfacto at the same image budget.
2. Comparable quality to full-budget Splatfacto using fewer images.

The second outcome needs a declared acceptable difference, not a failure to
reject a significance test. Choose any equivalence/noninferiority margin before
the new results; report its practical interpretation and uncertainty. Existing
two-repeat ranges are not confidence intervals.

## Fixed evaluation and spatial subsets

Use the canonical WRIVA held-out track as primary. Preserve all current
validation/reporting target identities and camera parameters. Extend the
existing training-pool farthest-point ordering without selecting by RGB quality
or method performance. Take nested prefixes of that spatial ordering:

| Capture | 100% | 75% | 50% | 25% | Validation | Reporting |
|---|---:|---:|---:|---:|---:|---:|
| t02 | 85 | 64 | 43 | 22 | 5 | 10 |
| t04 | 255 | 192 | 128 | 64 | 15 | 30 |

Counts use ceiling of the fraction of the non-evaluation training pool. Match
the exact selected identities between methods. Keep ground-truth pixels,
supplied poses, renderer recipe, actual GPU/backend and seed initialization
matched. Multiple nested ordering starts can later check subset sensitivity;
one deterministic ordering does not prove coverage has no effect.

Teacher exposure must obey the same budget. Geometric multi-view contexts and
anchors must be regenerated from the selected subset; subsetting a full-budget
multi-view cache can leak additional scene images. Independently computed
single-image features may be reused only with exact subset provenance and no
cross-image context. No validation/reporting RGB enters the held-out teacher or
student. The pretrained model's external training data is disclosed separately.

## Comparisons and reporting

Keep DreamSim primary and PSNR/SSIM/LPIPS secondary. Plot quality against actual
image count; preserve per-view failures. Compare FSGR and native at each budget
and against the full-budget native reference, retaining repeated zero-guidance
controls when estimating method effects. Match training-update budgets and
report actual wall time/primitive counts separately. Do not silently give FSGR
extra input images through initialization, teachers or calibration refinement.

Select the retained FSGR revision and hyperparameters on validation, document
all exploratory choices, and freeze them before confirmatory capture/seed and
final reporting evaluation. Completed full-pool native/disabled/L1/ADC runs and
paired empty-space runs are not substitutes for reduced-budget comparisons.
Feature-only/Full30k canonical endpoints are still incomplete.

Dense recreation can remain a secondary track. If every scored image is added
to training at every budget, describe its claim as needing fewer *additional
context images* to recreate observed views. It does not establish missing-view
sample efficiency, and total training counts include those evaluation images.

## Prior art and scope

[DNGaussian](https://arxiv.org/abs/2403.06912) and
[VGGS](https://ojs.aaai.org/index.php/AAAI/article/view/38074) already study
sparse-view geometric guidance. Fewer-image reconstruction is therefore an
established problem. A contribution requires a supported FSGR mechanism,
controlled comparisons and a reproducible operating boundary, beyond a change
of phrasing. Two WRIVA captures of one campus remain one site.
