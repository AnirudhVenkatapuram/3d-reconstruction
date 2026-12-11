# Remaining Paper2 tests, authorized29 October2026

The user requested the remaining tests after seeing both mixed quality and
the shifted-map diagnostics. These are validation experiments, not a claim of
positive confirmation. All GPU jobs use ml_at_uva/A6000; preserve prior stages,
failed fits and every validation view. Reserved reporting images remain outside
held-out student/teacher fitting and are not scored for method selection.

## 1. Paired spatial mechanism and content controls

Three t02 held-out seeds42/43/44. Native/FSGR-disabled updates0–1000 form one
complete prefix per seed. Restore parameters, moments, schedules, scaler,
density state, camera tensors/queues and all RNG; independently verify the
same next unmodified training forward before enabling any branch. Restore
again after this no-update probe. Controls fork at1001; final step29999.

Eleven branches: disabled, identical disabled repeat, dropout-only, error×dropout,
aligned attention×error×dropout, identical aligned repeat, vertical-only shift,
horizontal-only shift, original two-axis shift, row-profile-residual attention,
and leave-one-map-out template. Guided density strength.25; uncompensated
opacity dropout maximum.1, linear ramp1001–2000; feature/weighted-L1 off.
Axes use exactly the previous image-specific cached shifts. Residual guide is
the tie-aware pixel rank of the current stored rank map minus the row mean of
the other84 training maps; template is the rank of their pixelwise mean.
No RGB outside the85-image training pool enters a guide.
Leaving one map out does not remove that image from other teacher contexts;
the template control does not establish RGB independence from the current view.

Native density state is restored before a guided branch installs the feature
strategy; its additional saliency accumulators begin empty at the intervention.
This is a post-prefix causal intervention, not the original from-scratch recipe.
A prefix-ancestor tensor is propagated by stock split/duplicate/remove in every
branch to enable later occluder tracing. Log growth counts and periodically
selected ancestor/position/scale arrays. Ordinary CUDA trajectory variability
can persist; repeated branches measure it, not a confidence interval.

All11 seed42 canaries through2200 must restore full state, match the common
forward and exercise refinement, dynamic priority and full dropout probability
before releasing33 fixed30k endpoints. Read-only final checkpoint replay is
not a substitute for these training interventions. No quality-based stopping.
Shared5M population abort, no algorithmic point cap or selective pruning.

## 2. t04 diagnostic replication

Run seven frozen controls (zero/repeat/dropout/aligned/no-dropout/error/shifted)
on all three seeds after correctness canaries. Same settings as completed t02
dropout experiments. This is explicitly authorized diagnostic replication even
though the old t02 scientific screen failed; it is not the old automatically
eligible transport. The original prepared conditional stage remains untouched.
t04 has255 training/15validation/30reserved images and is the same campus,
not an independent site. No new tuning on t04.

## 3. Feature-loss and image-budget completion

Freeze a bounded, small-weight feature block separately from the placement
study. Complete matched-GT feature-only and original Full combinations at
beta1e-6/1e-5, retaining native and guidance-disabled controls. The earlier
beta.1 failures remain resource failures, not completed quality endpoints.
Use current canonical pixels and actual detached training GT processing;
teacher remains frozen and native RNG is restored after teacher construction.
Declare final30k training and601-step correctness checks before scoring.

The discovery block uses seed42: six arms (native, disabled, feature-only at
each beta, Full at each beta) for100% reconstruction and100% heldout, plus four
arms (native, disabled, feature-only beta1e-6, Full beta1e-6) at heldout50/25.
That is20 fits. Four additional Full-with-beta0 controls, one per protocol/budget
case, isolate the feature contribution from combined weighted-L1 and density
steering. Total24 feature/budget fits; no automatic architecture/weight sweep.
These Full variants use the original activation-derived saliency and matched-GT
feature objective, not the genuine-global-attention branch. Each case/arm has
its own correctness gate, with failed cells retained rather than silently replaced.

Compare fixed low-weight FSGR settings at100/50/25% of the original training
pool; fixed evaluation views and nested spatial subsets. Single-image teacher
caches may be restricted to subsets because their context is independent;
joint-view attention caches must be re-extracted, never merely filtered.
This block tests an activation-feature FSGR variant, not a reproduction of the
attention branch. Equal updates are the primary training budget; measured
runtime and per-image exposure are reported, so fewer images alone do not
establish compute efficiency. Additional independent-site evidence depends on
an actual available independent capture, not t02/t04 labels.

## Human review

Reference-only important-region proposals precede regional prediction review.
Use the five validation references for ongoing research; human choices made
after seeing prior predictions are disclosed as exploratory. Then rate blinded
native/disabled/aligned/shifted validation predictions, separately for local
detail and whole-image obstruction. No AI ratings are prefilled as human data.
Browser storage is local: export JSON to preserve/share annotations. Reserved
reporting predictions are not shown or scored during this review.
