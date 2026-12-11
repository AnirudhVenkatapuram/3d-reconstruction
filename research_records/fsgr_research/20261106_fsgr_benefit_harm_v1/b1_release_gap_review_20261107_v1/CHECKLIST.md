# Independent B1 readiness and next-gate checklist

Owner `/root/data_teacher`. Date 7 November 2026. Scope: active plan, current
candidate specs/receipts and code metadata; no scientific quality values, image
pixels, jobs, GPU work, edits outside this directory, or release decision.
Snapshot may become stale as other workers finish. **B1 is not ready for a
PASS on the evidence reviewed.** This is a gap checklist, not a phase decision.

Paths below are relative to `local_artifacts/fsgr_research/
20261106_fsgr_benefit_harm_v1/` unless otherwise stated.

## Evidence already established and its boundary

* `b1_master_20261107_v2/GUIDE_RECEIPT_22611778.json`: 85 t02 and 255 t04
  derived guide IDs and recorded file hashes match. This does not establish
  live map/camera/teacher use.
* `b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json` reports
  successful train RGB/token/context metadata and teacher-file checking for
  both captures. Preserve failed 22611952 and the subsequent test/lock-change
  incident in `DISCOVERY_V2_LOCK_CHANGE.md`. Neither audit proves real training
  data access or a restored trainer.
* `b1_master_20261107_v2/B2_CONFIG_RECEIPT_22612052.json` covers 24 B2
  capture/seed/arm configs with setup blocked. It checks model target and
  configuration identities, not the runtime model or GPU. It does not cover
  the B3 map-on strategy or CS construction.
* Source/package inventory 22611866 and metric-weight inventory 22612225 are
  observations, not complete executable/environment/metric source locks.
  `b1_master_20261107_v2/METRIC_ENVIRONMENT_OBSERVATION.md` records multiple
  Python/site-package paths and a separate DreamSim interpreter.
* `b1_restored_cpu_integration_20261107_v1/RECEIPT.md` exercises pinned trainer
  iteration and prefix verifier with synthetic sidecar/model/teacher/rasterizer;
  actual checkpoint restore and renderer semantics remain unobserved.
* B2/B3 draft matrices and B4/B5 v2 provisional recipes exist with correct
  counts. Their row hashes are explicitly null; they are not release specs.
  `b1_b4_b5_child_spec_draft_20261107_v2/README.md` distinguishes B4
  six-scene inference from B5 two-scene descriptive transfer.

## A. CPU design/implementation and master decisions still needed for B1

1. **Full immutable study locks and decisions.** The active base has no final
   `SOURCE_LOCK`, `DATA_LOCK`, `EXPOSURE_MATRIX`, `CONTRASTS`, frozen B2/B3
   child specs, or `B1_DECISION`. `b1_master_20261107_v2/EVIDENCE_INDEX_DRAFT.json`
   is an index only and does not bind a complete current runtime. Build/review
   exact dirty source, native backend, CUDA/module, dependency/interpreter,
   metric/preprocess, analysis, input, checkpoint and launch hashes. Reconcile
   and pin all 48 B2/40 B3 row identities, failure rules, nulls and tolerances,
   then issue a written master decision. Format/row checks that pass in
   `b1_b2_child_spec_draft_20261107_v1/` and
   `b1_b3_child_spec_draft_20261107_v1/` do not establish this lock.

2. **Runnable, fail-closed B2 provider and control integration.**
   `b1_combined_startup_20261107_v1/` contains a concrete source-pinned actual
   setup/restore candidate, route/teacher/resource composition, scheduler
   envelope and extensive CPU fixtures. Its provider/probe readiness flags are
   false and authority is unset; no normal training or setup path is released.
   Review/complete actual t02/t04 fitting-view mapping, common-prefix restore
   interface, exact RGB/loss capture, strategy and all six B2 arm startup paths.
   N and Z need their own actual native/wrapper correctness path; a feature-arm
   CPU fixture cannot stand in for them. Pin the *assembled* provider and
   transition gates rather than relying on individual prototype hashes.

3. **Teacher/view binding and exposure.** The active
   `b1_teacher_binding_20261107_v1/` directory was still being prepared at this
   review; no final receipt was present. Complete/review its actual train
   dataset/guide/camera/cache/teacher identity and fail-closed binding, then
   freeze fitting-only source paths and exposure matrix. A token-bearing cache
   is needed to enter the current matched-GT feature branch, but historical
   token-extractor weight bytes are unknown; matched-GT is recomputed live.
   Record that limit rather than calling the old token values a verified target.
   Prior reporting-source photo exposure belongs in the exposure matrix, not a
   claim that the new fitting path leaked targets.

4. **B3 implementability, not a B3 outcome.** The half-frame binding,
   feature-strategy resource guard and teacher/route/map CPU fixtures are in
   `b1_b3_half_shift_20261107_v1/`, `b1_b3_resource_guard_20261107_v1/` and
   `b1_b3_half_composed_20261107_v1/`. They are isolated candidates; no actual
   B3 driver, verified crop/pad/mask/camera geometry guard, frozen map-on
   configuration or CS adapter/callback policy is established. Finish a
   source-reviewed integration and specify exact scaler/absgrad/visible-mask
   order, global norm zero rules, priority integrity and route tolerances before
   B1's B2/B3 spec freeze. Do not infer actual map selection or held-out effects
   from the CPU fixtures.

5. **Preparation calibration and output/analysis tooling.**
   `b1_lpips_identity_lock_20261107_v1/` reconciles the 16 predetermined
   training IDs and recorded hashes, but actual camera indices are unset.
   `b1_lpips_rgb_calibration_20261107_v1/` hard-blocks its collector; it lacks
   an actual train-only view provider, verified LPIPS/VGGT runtime weights,
   fully covered state digest and real trainer integration. Prepare/review those
   pieces and freeze failure rules/inputs in B1; actual gradient measurement is
   **B2 correctness work**, before scientific outcomes, not a CPU prerequisite.
   `b1_master_20261107_v2/confirmation_contrasts.py` is an unfrozen analysis
   candidate; freeze the family, estimator/tolerances and scripts, with B5
   descriptive-only treatment, before outcomes.

6. **Slurm safety/cost implementation.**
   `b1_combined_startup_20261107_v1/RECEIPT.md` documents an envelope and
   CPU-tested watchdog, but an orphaned descendant survived abrupt parent
   death in a test and earlier process-observation failures remain. Review a
   versioned safe startup/termination/accounting approach, global inventory,
   throttle and trustworthy authority before any GPU use. A cooperative lease
   cannot prevent an unregistered third GPU. Do not erase failures, silently
   extend caps or assume a short instrumented step measures a full fit.

7. **Transfer choices / method track.** B4/B5 candidate recipes in
   `b1_b4_b5_child_spec_draft_20261107_v2/` are provisional, consistent with
   the amendment. `b1_master_20261107_v2/PRIOR_CODE_TRANSFER_AUDIT.md` says
   the independent density candidate shares gsplat rendering and lacks actual
   routes/maps/restoration/data/resource integration. Decide and document
   feasibility or an explicit future transfer gap without substituting by
   quality. `TRACK_A1_DESIGN_20261107.md` is a separate draft targeting t02/t04
   after B6; it is not evidence of improvement or authority for A1 fits.

## B. Real A6000 correctness and timing after B1 PASS, before B2 fits

* Execute only the separately released B2 correctness plan within its shared
  four GPU-hour preparation allowance, accounting from Slurm allocation through
  startup, failure and teardown. Verify actual NVIDIA RTX A6000 and global
  two-GPU scheduling, not just CPU mock scheduler outputs.
* Restore real parameters, optimizer parameter bindings/state, schedulers,
  scaler, strategy, RNG, cameras/queues and first RGB/photometric loss at the
  shared checkpoint. Historical first-forward `losses` is a whole-dictionary
  digest, not a separate prior photo-scalar receipt.
* Verify real N vs Z and live sham, the four feature routes, same-state
  parameter/ADC parity and intended nonzero differences; validate actual
  rasterizer signed/absolute accumulation order, mask visibility, scaler,
  training-view/teacher identity and callback/resource-guard behavior. Keep
  all failure and repeat observations. A diagram or CPU tensor test is not
  a GPU routing or held-out outcome.
* Measure the preselected LPIPS/VGGT gradients and freeze the coefficient
  before B2 quality outcomes. Validate actual pretrained network weights,
  evaluation behavior, input normalization and state preservation; all
  relevant cost counts in the same correctness allowance.
* Profile initialization and live teacher/backward paths through a real growth
  event and, where possible, a later population, then conservatively estimate
  fit/scoring costs. Old 11h42m–12h42m allocated runs concern a different path;
  they are a risk, not a new-path benchmark. A short sample cannot guarantee a
  30k-step one-hour fit. If the fixed cap is infeasible, write a resource gap
  or prospective redesign; do not automatically change recipe or launch fits.

Actual B3 correctness later needs its own phase-gated map-off/on, shifted-null,
CS, feature-strategy and resource checks. Passing B2 does not establish B3.

## C. Specifically deferred external-data gate, before B4 correctness or fits

`b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md` moves only detailed
external-scene checks out of B1. The six scene/split identities and basic
availability were fixed in `CONFIRMATION_SPLIT_IDENTITY_RECEIPT.json`; this is
not a full lock, and discovery cannot select replacements.

Before B4 correctness or fitting, write a CPU decision after the actual
external-loader/split/mask and full input-byte checks; verify train-only teacher
context, camera/image transforms and target-exposure accounting; report the
official target-assisted SfM and unknown upstream point-cloud exposure; and
resolve or expressly bound the train/truck scaling convention. The prospective
zero-origin scaling in `B1_CAMERA_CONVENTION_20261107.json` is not proof of
original resampling geometry. A failure is a data gap, not a negative result.
Before external quality outcomes, the B3 scientific gate and headline/direction
freeze must also pass. Later B5 still needs its own engine/objective data and
correctness checks; B4 readiness does not imply them.

## Master next action

Integrate the ongoing teacher-binding worker's result, reconcile the assembled
CPU source/data/provider gaps above, and write a master B1 decision only after
the actual B1 checklist is met. Reinspect `squeue`/`sacct -X` and source hashes
before any later submission. There is no basis in these receipts to mark B1
PASS, to claim an observed causal effect, or to open B2 scientific fits.
