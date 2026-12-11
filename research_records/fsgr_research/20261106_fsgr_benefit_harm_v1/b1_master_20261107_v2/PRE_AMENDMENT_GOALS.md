# Research goals and current state

Updated 6 November 2026. Owner: master, single session.

## Primary objective

Produce a main-conference Paper 2 that explains:

**Under what conditions does feature guidance change from helping to harming
unseen-view quality, and which interaction in training causes that change?**

FSGR and AUTH-94 provide the discovery case. The contribution must be new,
controlled, useful knowledge with independent confirmation. A new winning
method is optional. Merely documenting inconsistent runs is insufficient.
The publication objective is not yet achieved.

## Current decision and authorization

The user selected this question and requested new AGENTS/GOALS/PLAN plus a
literature/novelty check. This redesign and review are complete. The assessment
is **CONDITIONAL_GO_TO_FEASIBILITY**: the question could support a top-conference
analysis paper, but the exact mechanism and publishability remain unestablished.
No first-use, acceptance-probability or publication-readiness claim is made.

Read `github/jhapl-nerf/papers/paper2/FSGR_BENEFIT_HARM_NOVELTY_20261106.md`.
Novelty must exceed known stochastic densification, loss-to-growth coupling,
gradient conflict, scalar loss scaling and generic scheduling/decoupling.
The focused review includes CoR-GS, Drop-In Perceptual Optimization, FreGS,
Perceptual-GS, AD-GS, Effective Gaussian Management and related analyses.

The present request authorizes planning/review, not submission of the new
scientific matrix. A later execution instruction can advance sequentially
through passing gates without repeated routine permission. No new job, fit,
GPU correctness probe or subagent was started for this redesign.

## What the new study tests

Independently control whether feature gradients affect (1) parameter updates
and (2) direct adaptive-density statistics. Cross those routes with explicit
attention-based growth off/on. Add actual native, wrapper, live-graph sham and
global-gradient-scale controls. Separate numerical repeat variation, seed
variation, conditional effects, and metric/protocol conflicts.

This first "when" condition is a training configuration, not a classifier of
all scene types. Removing the direct feature-to-ADC route does not eliminate
indirect allocation changes caused by parameter updates. Claims concern policy
effects, not unique mediation fractions. The factorial disables saliency-weighted
RGB loss/dropout and is not a full reproduction of historical three-part FSGR.

Independent confirmation uses the six acquired scenes with strong SfM
initialization. Transfer separately changes the implementation and the feature
objective. A claim of sign reversal requires supported benefit and harm in
different conditions; a difference of effects alone is not reversal.

## Active phase board

| Phase | Purpose | Status |
|---|---|---|
| B0 | Archive, focused novelty review, new plan | COMPLETE: CONDITIONAL_GO_TO_FEASIBILITY |
| B1 | Reconcile AUTH-94; source/data audit; freeze child specs | READY_CPU on execution instruction |
| B2 | Four route arms plus native/wrapper controls; repeats | NOT_RELEASED; 48 fits, at most 52 GPU-h |
| B3 | Map context and scalar-magnitude controls | NOT_RELEASED; 40 fits, at most 44 GPU-h |
| B4 | Independent held-out confirmation | NOT_RELEASED; 132 fits, at most 138 GPU-h |
| B5 | Separate implementation/objective transfer panels | NOT_RELEASED; 80 fits, at most 84 GPU-h |
| B6 | Reproducible synthesis and publication/gap decision | NOT_RELEASED; terminal route, at most 6 GPU-h |

Active base: `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/`.
Root `PLAN.md` specifies matrices, contrasts, caps and stopping rules; immutable
design copy is `PLAN_DESIGN_v1.md` at the base. Maximum 300 final fits, 24 correctness
probes, 324 GPU-hours if every gate passes, within the prior330-hour envelope.
These are planning ceilings, not released work or statistical-power guarantees.
The task ledger is planning-only until source/input hashes and specs are frozen.

## Evidence already available

- AUTH-94: `local_artifacts/fsgr_research/20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.json`
  and `.md`; completion audit `20261105_94fit_completion_audit_v1/`. All 94 fits
  are preserved. Different protocols/components are not independent replicas.
- R1: `local_artifacts/fsgr_research/20261105_reliable_allocation_v1/r1/FINDINGS.md`.
  Native repeats diverged despite matched state/cameras. Feature-to-growth source
  coupling is possible; no specific held-out failure was causally assigned.
- R2: same closed-cycle base, `r2/DECISION.md`. Joint-history replay reduced
  training-loss RMS divergence by about 61–79% in four capture/seed cases.
  This was not held-out quality evidence or an isolated parent-identity effect.
- R3/R5: JRTG's scientific gate failed despite some metric gains. The closed
  cycle is terminal NO_GO; its failed remedy and costs remain preserved.
- Old U1: candidate count/shift/route/restore code and CPU checks exist; actual
  trainer/CUDA correctness is not established. Teacher source/weight hashes,
  guide-path coverage and data/camera locks need reconciliation.
- Six acquired scenes: bicycle, garden, room, train, truck, playroom under
  `/scratch/qzf7nj/wriva/fsgr_research/20261106_understanding_allocation_data_v1/`.
  Splits are provisional. Train/truck camera/image scaling remains unresolved;
  camera calibration exposure must be disclosed separately from renderer fitting.

## Publication gate and honest terminal outcomes

Required: substantial novelty against the closest work; valid selective
interventions; independent held-out support for a frozen conditional explanation;
a useful composition boundary; strong initialization; stated transfer; and all
negatives, failures, uncertainty and costs. Human preference or geometry claims
need suitable new evidence. A new best method is not required.

If the study yields only known effects, numerical noise, a local implementation
artifact or an isolated campus observation, explicitly state that the intended
main-conference contribution was not established. Terminal states are
SUPPORTED_EXPLANATION, SCOPED_FINDING, NO_NEW_EXPLANATION,
INCONCLUSIVE_PRECISION and INFRASTRUCTURE_OR_DATA_GAP. Only the first is a
candidate for the intended manuscript; even it is not an acceptance guarantee.

## Continuity and inactive work

The U1–U6 allocation/alignment plan is superseded. Its prior gap decisions,
reopenings and artifacts remain history, not current release instructions.
Exact previous roots and SHA-256 hashes are recorded in `b0/ROOT_ARCHIVE.json`.
The new phase IDs prevent confusion with old running/completed receipts.
Paper 1 stays separate and paused. Camera recovery, structure preservation,
sparse-view methods, new remedies and threshold/teacher searches remain inactive.

Scheduler inspection at redesign found only unrelated interactive job 22570563
under ml_at_uva. It was left untouched. See b0/SQUEUE.txt and b0/SACCT.txt and
recheck live state before any submission. Use actual A6000 and at most 2 global
project GPU jobs. Work remains in one session unless the user requests otherwise.

Next eligible action: execute B1's evidence/source/data reconciliation and
child-spec freeze. Handoff: `local_artifacts/session_handoffs/B0-fsgr-benefit-harm-redesign.md`.

> **User update, 6 November 2026:** Both the FSGR improvement track and the
> benefit/harm understanding track are authorized to begin. See
> `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/TWO_TRACK_START_20261106.md`.
> Work in one session. B1 preparation is open; scientific phases remain gated.
> The method track requires its own frozen specification and budget before jobs.

> **Execution update, 7 November 2026:** B1 and method-track preparation are
> IN_PROGRESS. AUTH-94 and data receipts were audited; the proposed C10 has no
> validated historical fit. Historical 30k live-feature runs took 11.7–12.7 h
> process wall time excluding scoring, creating a serious feasibility risk for
> the 1 h/fit cap; this is not Slurm allocated GPU time and the new path is not
> yet measured. Six candidate splits are disjoint/complete, but train/truck
> scaling provenance, actual split enforcement and teacher/exposure locks remain
> open. Existing routing prototypes do not implement all B arms and lack actual
> GPU trainer correctness. See `local_artifacts/session_handoffs/
> two_track_evidence_20261107.md`, `two_track_data_20261107.md`, and
> `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/
> B1_ROUTE_AUDIT_20261107.md` (join wrapped path lines). B2–B6 and method
> scientific jobs remain NOT_RELEASED. No jobs submitted in this update.

> **User direction, 7 November 2026:** Understanding has substantially higher
> priority. Improvement means held-out performance on the real t02/t04 campus
> captures. Retain independent external scenes for broader claims, and audit
> prior reporting-test exposure before calling any t02/t04 evaluation fresh.
> Both tracks are authorized to proceed through their existing gates; no extra
> budget or scientific phase is released by this note. Causal estimands and
> limits: `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/CAUSAL_INTERPRETATION_20261107.md`.

> **User priorities and work, 7 November 2026:** Understanding is the primary
> objective; improvement specifically targets held-out t02/t04. New causal
> interpretation and an unfrozen t02/t04 method draft are in the active base.
> Versioned B1 route contract and candidate adapter passed synthetic CPU checks
> for five routes; actual trainer/CUDA/state/visibility/teacher and runtime
> correctness remain unverified. B1 is IN_PROGRESS, not a release decision.
> Reporting-test freshness for t02/t04 requires a separate full exposure audit.
> No scientific jobs submitted. See `b1_route_contract_v1/WORK_RECEIPT.json`.

> **B1 execution update, 7 November 2026:** Understanding remains higher priority;
> improvement targets t02/t04. A new five-arm route candidate and scalar control
> passed synthetic CPU checks only; no trainer/GPU release follows. CPU job
> 22608585 COMPLETED 0:0 under ml_at_uva for a bounded historical t02 image
> identity audit. Current t02 reporting image_000092 maps to the same source
> JPEG as an old test; current image_000030/000090 also have matching historical
> interleaved scored stems and raw source paths. Old processed images and past
> selection/viewing history remain incompletely traced. Separate-model historical
> training/evaluation exposure must be disclosed, not confused with current
> candidate training. See `b1_exposure_overlap_v1/` and the active method draft.
> B1 remains IN_PROGRESS; B2–B6 and method scientific fits are NOT_RELEASED.

> **B1 update, 7 November 2026:** Understanding has priority; improvement targets
> t02/t04. Five-route candidate passed synthetic CPU checks, but is not integrated
> or CUDA-verified. CPU jobs 22608585 and 22608646 completed 0:0; the latter
> rehashed four checkpoint/sidecar pairs and the current teacher model/config.
> All 10 t02 and 30 t04 reporting-source photographs occur in separate historical
> target-included training manifests; old test/scored overlaps and prior selection
> history require disclosure. This does not prove leakage into the new candidate.
> Causal estimands, implementation limits and both tracks' next actions are in
> `local_artifacts/session_handoffs/B1-two-tracks-20261107.md`. B1 is
> IN_PROGRESS and scientific phases remain NOT_RELEASED.

> **B1 camera convention, 7 November 2026:** For train/truck, the prospective
> paired-arm convention is the existing zero-origin proportional camera scaling
> probe. The derived camera hashes were rechecked. Original image resize/crop
> and pixel-origin provenance remain unknown; a half-pixel convention differs
> by about 0.25 px, which is not an exhaustive error bound. This is a documented
> analysis convention, not a claim of exact recovered calibration. Inputs,
> trainer image/camera mapping, exposure and teacher locks still need checking.
> See `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/B1_CAMERA_CONVENTION_20261107.json`.

> **Prospective Track A1 amendment, 7 November 2026:** The draft method design
> reuses B2 C10/N/C00/C11 checkpoints for t02/t04 reporting evaluation after
> all B2 work is audited, a predeclared validation screen passes and the
> understanding study reaches B6. A1 adds no fits; up to 4 GPU-hours for scoring
> share the existing 6-hour B6 allowance, with B6 having first claim. A1+B6
> cannot exceed 6 and the overall cap remains 324 GPU-hours.
> Historic image exposure is disclosed; do not describe those source images as
> globally untouched. No A1 tasks are frozen or released. Full historical FSGR
> is not represented by these arms, so no superiority claim follows. See
> `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/TRACK_A1_DESIGN_20261107.md`.
