# Held-out attention follow-up: placement controls and strength

Frozen six-arm follow-up specified after the first four seed42 held-out results,
28 October2026. This is validation-guided exploration, not an independent
confirmation of a chosen winner. All outcomes, including failures, are retained.

At specification time, native/disabled/static-attention/error-only DreamSim is
0.335888/0.288301/0.262696/0.334202 on five held-out validation views. Other seeds
and the attention×error/shifted-product controls have not completed. About85%
of the observed native-to-attention mean reduction comes from image055. Neither
a general improvement nor a task-important-region benefit has been established.

## Fixed comparisons

Use the same canonical t02 85-image student/teacher training pool and fixed
WRIVA cameras. Allfive validation and ten reporting images are absent from both
student training and guide extraction. Score only the five validation images.
Use native50k random initialization, seeds42/43/44, final30k updates, and A6000
GPUs under ml_at_uva. Preserve the frozen model, photometric loss, original
attention definition, native schedules, and the same5M resource abort. Feature
loss and weighted L1 remain off. No quality stopping or automatic promotion.

The six new arms are:

| Arm | Guide | Density strength |
|---|---|---:|
| Shifted attention ADC | Existing cyclically shifted genuine attention |0.25|
| Magnitude ADC | Existing context-matched feature magnitude |0.25|
| Uniform ADC | Constant0.5 everywhere |0.25|
| Template ADC | Mean of the other84 training attention rank maps, reranked |0.25|
| Weaker attention ADC | Existing genuine attention |0.125|
| Stronger attention ADC | Existing genuine attention |0.5|

This adds18 fixed full fits. Existing native, disabled, and genuine-attention0.25
reference fits are reused by predeclared experiment/seed identity, not by quality.
Their pending outcomes remain pending until completed. We do not choose among
historical baseline reruns. The afterany collector waits for both experiments,
keeps all expected rows, and reports paired per-view/seed contrasts.

Uniform0.5 tests generic threshold reduction and additional growth. It does not
force exactly equal Gaussian count or compute; record both. The template tests
whether a shared spatial pattern can explain the apparent benefit. It excludes
the current **map**, not its RGB from the source contexts of other maps. All
such contexts use training images only. No claim of leave-one-image-out teacher
inference is made. The source attention rank maps are averaged in float64;
tie-aware percentile normalization keeps the template on the same guide scale.

Six601-update canaries must pass the native RGB, initial state, actual refinement
at600, finite/resource, and exposure checks. Their initial states must also
match the existing native canary. Only then release all18 full fits. Runs are
limited to three concurrent GPUs. Based on the measured~15–22minute full fits,
request onehour per full job and tenminutes per canary to improve scheduler
backfilling; retain any actual wall-time failures rather than score short runs
as final endpoints.

## Analysis and next decision

DreamSim remains primary, with PSNR/SSIM/LPIPS, per-view errors, counts and time.
Retain all views and seeds. Compare each arm with the same-seed native,
guidance-disabled, and genuine-attention0.25 fit. No best seed/checkpoint
substitution and no reporting-view selection are allowed.

Visible important-region preservation remains a separate hypothesis. The current
AI-selected crops are exploratory, and no independent human region annotations
have been supplied to the research artifacts. Do not call attention weights an
importance ground truth or claim regional improvement from a global metric.

Before any broader claim, lock a candidate and test it on an additional capture
and independent runs, then use reserved reporting targets under that locked
protocol. A positive screen is a reason for confirmation; three seeds within
one capture do not establish significance or scene-level generalization.
