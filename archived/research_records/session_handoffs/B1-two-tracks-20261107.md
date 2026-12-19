# B1 / two-track continuation — 7 November 2026

Owner: master. Status: IN_PROGRESS. Understanding is significantly higher
priority. Improvement refers to held-out t02/t04 real campus captures. Both
tracks remain authorized; all scientific gates and budgets remain in force.

## Work completed in this continuation

- Archived previous roots and updated user priorities in AGENTS.md, GOALS.md,
  PLAN.md. Causal estimands and limits are in the active base's
  `CAUSAL_INTERPRETATION_20261107.md`.
- Created `b1_route_contract_v1/route_contract.py` and `route_adapter.py`,
  derived from old U1 candidate code. All five C arms obtain photo/combined
  statistics with two extra backwards, use a candidate native-radii mask for
  CS and fail closed on invalid loss/scaler/callback/backward mismatch. This
  code is not attached to a submission path. Synthetic `check_synthetic.py`
  passed on CPU, including guards. GPU/trainer/teacher/state/visibility and
  runtime parity remain unverified. Hashes in `WORK_RECEIPT.json`; draft only
  `B2_SPEC_DRAFT_20261107.json` is NOT_FROZEN_NOT_RELEASED.
- Adapted the old fitting-only teacher guard to all five B arms, with an added
  refusal for a preloaded teacher without verified identity. Six CPU mock guard
  tests passed. A separate CPU mock check composed the teacher guard and all
  five routes and passed same-state parameter/ADC parity and difference checks.
  This is not actual VGGT, CUDA, data, checkpoint restoration or trainer proof.
- Chose the prospective zero-origin proportional camera-scaling convention for
  Tanks & Temples train/truck, using pre-existing quality-blind probe artifacts;
  verified both derived camera hashes. Original resize/crop/coordinate provenance
  remains unknown, and actual trainer/data/exposure verification remains open.
  See `B1_CAMERA_CONVENTION_20261107.json`.
- Drafted `IMPROVEMENT_T02_T04_DRAFT_20261107.md` and
  `TRACK_A1_DESIGN_20261107.md`: C10 is an unproven candidate; if the fixed
  validation screen passes, the 32-task draft evaluates shared B2 checkpoints
  on t02/t04. Zero additional fits; A1 scoring is capped at 4 GPU-hours within
  B6's existing 6-hour allowance, with B6 having first claim. Total remains
  324h. A1 waits until understanding reaches its B6 decision, uses disclosed
  historical exposure, and does not compare historical three-component full
  FSGR. The design and task list are not frozen/released.
- CPU job 22608585, ml_at_uva/standard, COMPLETED 0:0 in 9s. It compared exact
  bytes/decoded RGB for fixed t02 test manifests. Old/new processing differs and
  one old manifest is absent; do not interpret nonmatches as absence of overlap.
  Source linkage found current t02 000092 maps to a source JPEG on an old test
  list. Old interleaved metrics list 000030/000090; corresponding raw symlinks
  resolve to canonical sources. Receipts under `b1_exposure_overlap_v1/`.
- Two explicitly authorized read-only agents finished: teacher/prefix handoff
  `two_track_teacher_prefix_20261107.md`, exposure handoff
  `two_track_exposure_20261107.md` and machine-readable exposure mapping. All
  10 current t02 and 30 current t04 reporting source photos occur in separate
  historical target-included training manifests; one t02 and three t04 sources
  also occur in old test manifests. This does not show new candidate leakage or
  prior selection/viewing influence. Old images_4 derivation is not fully audited.
- CPU job 22608646, ml_at_uva/standard, COMPLETED 0:0 in 18s: all four 1000-step
  checkpoint/sidecar pairs and current VGGT model/config hashes matched (10
  records). `b1_input_hash_20261107/FINAL_RECEIPT_22608646.json` records scope.
  This is byte identity, not a restore or proof of historical token-cache teacher.
- Current base feature code requires a token-bearing guide even for live
  `matched_gt`; the saliency-only attention cache is insufficient, and older
  token extraction lacks a teacher-weight hash. The candidate rejects detached
  zero feature loss, but full teacher/context/provenance integration is missing.
- Historical live-feature full fits took 11.7–12.7h process wall time excluding
  scoring; B2 permits 1 GPU-hour/fit. This is not allocated GPU time and not a
  benchmark of the new adapter. Its actual cost must be measured in the gated
  representative correctness phase. No quality-guided cap or setting change.

## Next work and limits

Finish B1: audit and bind fitting-only teacher/token sources with current weight
identity and fail-closed batch/camera guard; resolve derived-guide aliases;
finish t02/t04 reporting-view selection/exposure history; prepare new B2/B3
data/source/spec locks and actual trainer adapter integration with complete
state restoration; audit train/truck camera scaling for independent scenes.
Run only CPU bookkeeping in B1. Make a written B1 decision after all gates;
then, on PASS, use the separately gated A6000 correctness budget to verify the
actual renderer, first RGB/loss/gradients, state, teacher and timing before any
scientific fits. If cap infeasible, write a gap or new prospective master design.

Track A: resolve the draft source/data and reporting-exposure locks and freeze
the C10/native/sham/coupled comparisons before A1, including the shared cap.
Do not count B2 validation discovery as independent reporting evaluation.
Current prior exposures do not alone prove the new candidate used held-out RGB;
do not falsely call the set never exposed. A comparison with historical full
FSGR requires a separately designed and budgeted phase.

All existing negative results and old frozen artifacts remain unchanged. No
GPU job, scientific fit or quality scoring was submitted here. Last live squeue
showed only unrelated interactive job 22605888; it was left untouched. Both B1
CPU jobs above completed. Recheck squeue/sacct before any submission. B1 is not
PASS; B2–B6 and method scientific jobs remain NOT_RELEASED.
