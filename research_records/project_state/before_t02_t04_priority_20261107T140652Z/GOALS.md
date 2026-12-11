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
