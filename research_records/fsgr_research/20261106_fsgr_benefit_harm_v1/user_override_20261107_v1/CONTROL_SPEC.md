# Revised control and diagnostic scope — 7 November 2026

User direction supersedes earlier C01 and signed-CS definitions. Active route
arms are C00, C10, C11, CS, with N and Z reference arms. C01 and shifted-map
experiments are deferred. Removing C01 removes the feature-to-ADC-only cell:
C10 versus C11 is a controlled direct-ADC-policy contrast in the presence of
feature parameter updates, not a full 2x2 interaction or natural mediation.
The earlier 24/48-row audit replacement reconstructs the *old* C01 matrix and
is historical setup-identity evidence, not a complete audit of the new CS
runner and revised source. A separate final audit must cover the revised arms.

CS: alpha=norm(combined_abs[visible])/norm(photo_abs[visible]), float64 norm,
using unscaled pixel-coordinate rasterizer absgrad vectors on the same view.
Scale photo_abs by alpha; both zero -> 1; zero denominator with positive
numerator -> error. This matches the flattened absgrad L2 norm before W/H
normalization, not generally after it or after average-over-view accumulation.
C00/C10 use photo absgrad; C11 uses combined absgrad. CS shares C11 parameter
loss. All four keep the same extra captures. Per-step within-state CS equality
is asserted by the smoke script; independently trained arms may have different
camera/RNG/numerical trajectories and cannot be compared as if same state.

Map-on candidate: at each refinement, let p_i be mean sampled priority since
last refinement for each Gaussian observed at least once. c=mean_i p_i with
equal weight per observed Gaussian, factor_i=1+0.25*(p_i-c), threshold_i=tau/
factor_i. Unobserved Gaussians get factor 1. Mean factor across observed
Gaussians is 1, also across all Gaussians if unobserved use 1. This does not
guarantee mean reciprocal threshold is exactly tau, nor equal counts or equal
effects across visibility/covariate strata. Due to strict convexity, average
threshold is >= tau for nonconstant factors. One cannot simultaneously have
both an exactly unit arithmetic mean factor and exactly unchanged mean inverse
factor for nonconstant positive factors. Report both quantities. The candidate
is isolated and not yet integrated in a trainer or released for discovery.

Teacher: retain matched_gt until cache equivalence is demonstrated at exact
step-dependent downscale/mask/background and preprocessing. Historical cache
uses Lanczos while the live path uses the trainer GT and bilinear resize. One
view or stage is insufficient to prove equality for all training states. The
smoke compares encountered cache entries to matched live tokens and records
max/mean/RMS differences; it makes no silent objective change.

Smoke: t02 seed 42, N/Z/C00/C10/C11/CS independent restored runs, 1001..1100,
map off, real trainer/teacher/gsplat, A6000, two GPU global throttle. This is a
correctness test, not a scientific discovery fit. Every event and failure is
recorded; no quality endpoint, heldout scoring, or selection. 1010..1100 is
only an early ADC-window timing sample; post-15000 runtime is not measured.
The bounded test is user-authorized independent of the former one-hour fit
gate; other publication/scientific/data controls remain. Observe all task
states before any retry. Account every allocated GPU-second.

Scheduler note: while array 22635049 was pending, its per-task wall allocation
was reduced from the submitted three hours to 90 minutes with scontrol to
improve scheduling; this is an execution timeout for the 100-step diagnostic,
not the removed per-fit scientific budget gate. A timeout must remain recorded
and cannot be treated as a correctness pass.
