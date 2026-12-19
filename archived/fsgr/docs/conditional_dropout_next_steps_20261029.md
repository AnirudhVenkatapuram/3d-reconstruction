# Complete replication before choosing the next experiment

Declared while only seed42 has the complete five-arm interaction and the new
error/shift controls have no quality results. The original cohort now has9/15
endpoints, including seed43 zero0.274018/repeat0.336264/dropout0.319870 and
guidance0.298886; its combined result remains pending. Zero-repeat variation is
therefore material and must not be hidden by choosing the stronger comparison.

## Validation screen; not an automatic publication decision

Wait for all15 interaction fits, all6 new attribution fits and their fixed-crop
scores. Preserve failures. Eligibility for locked transport requires:

1. Complete, successful final30k endpoints for all21 declared cases, identical
   target pixels and DreamSim weights, and successful dropout audits.
2. Combined mean whole-image DreamSim lower than **each** of zero, zero-repeat,
   dropout-alone, guidance-alone, error-plus-dropout and shifted-product-plus-
   dropout, averaging all three seeds and all five views equally.
3. Combined whole-image DreamSim lower in at least two of three seeds against
   each of those controls.

This exploratory rule is declared after seeing seed42 and part of seed43. It is
not a preregistered statistical test, a significance claim or a definition of
publication readiness. Record per-view regressions, other metrics, Gaussian
counts, timing and regional results even if the screen passes.

The separate regional hypothesis needs lower crop means against both zero-rate
controls and improvements in at least two seeds per control. These fixed
AI-defined crops cannot prove human importance or readability. The first-seed
combination actually worsens crop DreamSim to0.243027 vs0.179647/0.206034.

If the whole-image screen passes, stop changing the method and release the
already fixed t04 transport study: seven arms, three seeds, same hyperparameters,
255 training images,15 validation targets,30 unscored reporting targets,
training-only VGGT image contexts, A6000, ml_at_uva. Include both repeats,
single components, error and shift controls. t04 is another capture at the same
campus, not an independent site. Transport remains a test, not presumed success.

If any original endpoint fails, record an incomplete experiment; do not route
an infrastructure failure into an automatic new architecture search.

## Conditional consistency fallback if the completed method screen fails

Prepare an isolated adapter, but release it only if all21 endpoints complete
and the above validation screen fails. Preserve the native **full-render GT
objective**, use full-render RGB for the attention/error map, and add:

`0.1 * [ (1-ssim_lambda)*L1(full, dropout) + ssim_lambda*(1-SSIM(full, dropout)) ]`.

Both render branches differentiate, as in the inspected
[official DropoutGS LLFF loss](https://github.com/xuyx55/DropoutGS/blob/main/train_llff.py).
The [paper, Section3.3](https://arxiv.org/html/2504.09491v1#S3.SS3) explicitly
distinguishes full-render supervision from GT supervision of a dropped model.
This adapts that mechanism only; it does not reproduce the full method, its
depth/edge strategies, neural color renderer or all its hyperparameters.

Use unscaled opacity dropout with maximum0.1, warmup1000/ramp1000, preserving
the current private seed/step generator. Match the auxiliary render's camera,
resolution and background exactly. Restore primary ADC info and sampler RNG;
the auxiliary projection is not used to accumulate separate density statistics.
The consistency gradient can still affect the full projection and Gaussian
parameters; this route is explicit. Do not detach either RGB branch or replace
the primary photo objective. Evaluation renders all primitives.

Five arms: zero, exact-recipe zero-repeat, consistency alone, attention×error
alone, and both. All three seeds, final30k, same85 t02 training RGB/5 validation/
10 unscored reporting targets, feature loss/weightedL1 off, WRIVA cameras,
A6000/ml_at_uva. No parameter sweep or quality stopping. This is another
validation-selected experiment, not confirmation. Any eventual gain still needs
attribution and locked transfer checks.

Five2201-step GPU canaries must pass before15 full fits. Check exact step0
native RGB/initial state, finite training, native refinement, both nonzero RGB
gradient routes at full strength, unchanged RNG, matched backgrounds, unchanged
primitive order, and primary ADC-info restoration. Zero weight does not run an
auxiliary render. Seven focused CPU consistency tests and the16 existing
dropout/follow-up tests plus14 global-attention tests pass (37 total).

The controller may release one of these fixed next stages. It may not declare
a paper publishable or score the reserved reporting views.
