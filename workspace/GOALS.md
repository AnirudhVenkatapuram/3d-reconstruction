# User-directed t02/t04 refinement comparison — 21 November 2026

User authorizes testing published modifications on the known-failure t02/t04
captures using the existing85% renderer-training split, then says continue.
Active experiment: `local_artifacts/fsgr_research/20261121_t02_t04_refinement_v1/`.
Frozen SPEC.json defines12 component continuations:2captures x2seeds42/43 x
native absolute-gradient(.0008), signed-gradient(.0002), and native plus cloned-
opacity compensation. Existing native already has AbsGS-style accumulation.
This is component transplantation from common native step1000, not full-paper
reproduction or post-training local repair. Signed contrast changes statistic
and documented threshold together. Clone correction changes cloning only; it
is not gsplat revised_opacity (which affects splitting in this installed code).
No feature teacher/map or new capture percentage is introduced.

CPU clone-operation invariants pass. Actual-trainer smoke23292163 submitted as
0-2,6-8 with no throttle,20min/task,max2allocated GPUh. Full12fit array is NOT
RELEASED until SPEC correctness gates and SMOKE_AUDIT pass. Full fits have2h/task
ceilings,max24allocated GPUh; total scope including failures/recoveries26GPUh.
Use ml_at_uva and frozen RTX A6000. Scheduler/QoS governs concurrency; no internal
project cap or future array throttle. Preserve all outputs and failures.

Measure full-view mean/tail DreamSim and PSNR/SSIM/LPIPS/counts/costs on the
existing validation views, plus all fixed3x3 regions. These are exposed discovery
captures, not fresh independent confirmation. Legacy failure tags do not label
new validation crops automatically; blinded human labels are not yet present.
No blur-removal or geometry claim follows from local DreamSim alone. Test RGB
must not guide selection. Other paper adaptations require their own source,
compatibility and applicability audits before any new matrix. This direction
opens this bounded component study, not B4 confirmation or unrestricted remedies.

Next: inspect all6 smoke accounting/receipts and exact first-step comparisons;
release only passing eligible12 endpoints within the frozen budget, otherwise
preserve the gap and diagnose. Continue original source reconciliation as a
separate gate for claims involving core44/attention16. Publication goal unmet.

---

## User concurrency override — 16 November 2026

The user removes the internal16-GPU project-wide maximum and requests no
per-array throttles for future submissions. Use available scheduler/account/QoS
capacity without an internal concurrency cap. This supersedes all earlier
internal two-/sixteen-GPU and array-throttle rules. Existing scientific gates,
per-job resource/time budgets, frozen paired hardware requirements and account
preferences remain in force. Do not bypass scheduler limits or alter frozen
scientific comparisons. Running arrays are unchanged unless explicitly updated.

# Failure-mechanism literature direction — user authorized 15 November 2026

The user requests research across reconstruction failure modes, beginning with
an audit of known causes/remedies so established mechanisms are not presented
as novel. Literature triage and CPU measurement preparation are complete in
`github/jhapl-nerf/papers/paper2/FAILURE_MECHANISM_LITERATURE_20261115.md` and
`local_artifacts/fsgr_research/20261115_failure_mechanism_literature_v1/`.
Most broad suggested questions have substantial prior answers. The remaining
candidate is a selective feature-route/growth-policy interaction producing a
specific measurable failure beyond known causes; novelty and the effect are
unestablished. Include opacity, detail loss, dynamics, reflection/transmission,
background and peripheral failures in measurement; do not assume one cause or
promise universal removal. Preserve the eight-tag historical taxonomy.

Continue the existing RECONCILE -> MEASURE -> INTERVENE -> PREDICT -> CONFIRM
sequence below. Next eligible work is read-only reconciliation and saved-log
feasibility against the new measurement draft, then exact bounded diagnostic
specifications if supported. Any remedy experiment needs its own frozen claim,
known-remedy comparators, removal/recovery endpoints, exact rows and budget.
This direction grants no automatic large matrix, extra seed, favorable rerun,
or waiver of correctness/exposure/confirmation gates. Existing paired A6000
assignments, resource caps and immutable evidence persist. No new GPU jobs were
submitted for this review. No running-job status was refreshed in this review.
Main-conference publication through new causal understanding remains unmet.

---

# Active mechanism sequence — user authorized 16 November 2026

This sequence supersedes inconsistent pending-work statements below. Publication
through causal understanding remains the objective, not an established result.
No direction of benefit or harm is assumed. Existing scientific gates persist.

1. RECONCILE: audit actual core44/attention16 source, configurations, prefixes,
   teacher/inputs, callback ordering and growth policy behavior. Aligned in the
   two harnesses is not presumed equivalent. Audit user-requested repeat23010867
   when complete (both tasks still RUNNING at last check). Preserve all runs.
   Separate implementation differences from execution variation. Deliver a
   source/config comparison and explicit resolved/unresolved discrepancy decision.
2. MEASURE: before fresh diagnostic outcomes, freeze a small candidate set:
   growth-threshold proximity, feature-route candidate changes, spatial overlap
   with training-image error, and parent-selection concentration. Check which
   historical logs support each; missing arrays are a data gap. Define formulas,
   populations, timing and spatial projection before new probes. These are
   hypotheses, not predictors validated by final-score correlations.
3. INTERVENE: freeze bounded common-state probes contrasting aligned/permuted/
   uniform/error-only and route C10/C11 where needed. Use identical restored
   prefix, complete state and camera sequence; test manipulation and numerical
   parity. No new full fits until exact rows/source/input locks/runtime budget
   and correctness release are written. Keep original failed parity disposition.
4. PREDICT: select one supported condition/mechanism, alternatives, directional
   contrasts, practical margins and explicit falsifiers. Recheck novelty against
   the exact claim. Conditions measured after treatment are not unbiased scene
   classifiers; prefer common-prefix measurements. No outcome-selected subgroup
   or threshold sweep. If no supported explanation emerges, stop at scoped or
   inconclusive B6 synthesis rather than auto-expanding experiments.
5. CONFIRM: independently restore all12 external prefixes and verify train-only
   teacher contexts, then freeze the exact six-scene confirmation rows, analysis,
   precision and budget before fresh quality outcomes. Current180-row candidate
   is a blocked superset. Confirm manipulation, heldout effect and predicted
   condition; average seeds within scenes, preserve all metric/tail conflicts.
   B4 outcomes remain unreleased until these gates pass. B5 transfer follows only
   an eligible supported claim. Finish at B6 with manuscript candidate or gap.

Current concrete actions: read-only source/config reconciliation and diagnostic
feasibility audit; monitor23010867. External restoration failure inspection found
an inherited initialization-point-count assertion being applied AFTER loading
step1000. A grown checkpoint need not match the initial SfM population. This is
an audit-harness defect candidate; verify split identity separately and compare
restored population to the saved checkpoint. Preserve failed attempts. A repaired
restore must also use a new logging/output directory, not write into the prefix.

No new seeds, quality-selected reruns, remedies or external outcome fits released
by this sequence. New bounded diagnostic specs and budgets are required before
GPU launch. Global maximum16 GPUs, frozen paired A6000, prefer ml_at_uva.

---

## Authoritative current state — 15 November 2026

This section supersedes inconsistent historical status, phase-size and budget
statements below. Preserve all historical evidence. Main-conference publication
through a new causal understanding result remains primary and is NOT achieved.
Work in this session; subagents only for explicitly authorized bounded parallel
work. Global maximum16 project GPUs; prefer ml_at_uva. Current paired work stays
on frozen RTX A6000. No fresh B4 outcome fits are released.

- AUTH-94: all94 endpoints audited. Growth blocks use t02/t04 seeds42/43/44;
  feature/control blocks use t02, with heldout and target-included reconstruction
  kept separate. Three-seed descriptive consistency is not independent confirmation.
- Core44: all44 endpoints validated with one preserved infrastructure recovery.
- Attention16: ALL_16_VALIDATED in publication_revision_20261113_v1/
  RECOVERED_ATTENTION_AUDIT.json. Recovery22956570 and collector22956640 completed.
  Aligned C11-C00 mean DreamSim is +.042349,+.017870 at seeds42/43 (harm),
  contradicting core44 aligned benefits -.04645,-.02935. This contradiction is
  also present in PSNR/SSIM/LPIPS; reconcile sources/execution before mechanism claims.
- Within attention16 C11, permuted-aligned improves all four metrics at both seeds:
  DreamSim -.030918,-.014145; PSNR +.3071,+.6470 dB; SSIM +.0062,+.0064;
  LPIPS -.0207,-.0174. Scoped promising finding, not proof of general attention
  uselessness, native superiority, or fresh-scene reproducibility.
- Permuted C11-C00 DreamSim: seed42 -.023373; seed43 +.006083. PSNR/SSIM/LPIPS
  improve at both seeds, so preserve the metric conflict.
- DreamSim-only ten-pass scoring:23006703 failed before scoring (wrong environment).
  Recovery23010789 completed: all ten passes exactly match original per-image
  scores, zero scoring variation. Use /scratch/qzf7nj/conda/envs/
  fsgr_dreamsim_recovery/bin/python for DreamSim0.2.1 open_clip_vitb32. This is
  scoring repeatability, not training replication or human preference evidence.
- User-requested execution repeat23010867: tasks9(C00) and13(C11), t04 seed43
  permuted, both RUNNING at this update (~6h elapsed). Same frozen prefix/settings,
  new outputs; retain originals regardless of quality. Spec/launch sources:
  permuted_seed43_repeat_20261115_v1/. At most2 GPUs;24h/task ceiling,48 allocated
  GPU-hour maximum. This explicit repeat authorization grants no extra repeats.
- Diagnostics: CPU replay22956641 and GPU replay22958899 pass identical-input
  optimizer checks; actual hook probes22958901 pass nonmutation checks. These
  narrow checks do not waive the original sparse-scale independent-run parity
  failure or prove all-step equivalence. Full-history summary audit passed1845
  events; exact permutation histograms rely on runtime assertions, not saved arrays.
- External12 prefixes exist with matching hashes. Independent restoration
  array22967151 FAILED all12 rows; root cause not yet diagnosed. Initial22967148
  was cancelled for generated cwd error and preserved. B4 restore/teacher gates
  remain open. Prefix metadata alone is not fresh-process restore evidence.
- All heldout campaigns use85% renderer training: t02 85/100, validation5,test10;
  t04 255/300,validation15,test30. Attention16 uses t04 only; core44 uses both.
  AUTH-94 reconstruction fits use100% t02 including evaluation RGB. Supplied
  all-view SfM is target-assisted calibration; distinguish this from renderer
  and teacher RGB exposure. The100 directory label is an image budget, not a
  heldout training percentage. No independent external-scene quality confirmation.

## Next eligible actions and gates

1. Monitor23010867; validate complete training/checkpoint/evaluation receipts for
   both arms. Compare each arm with its original, then compare C11-C00 mean/tail
   and all secondary metrics. Preserve negative outcomes; no favorable-run selection.
2. Reconcile core44/attention aligned differences: source/config/prefix/input/
   route/policy/optimizer audit, plus execution-repeat evidence. Nominally aligned
   policies are not presumed interchangeable. Distinguish optimizer amplification,
   stochastic growth and implementation changes; no post-hoc tolerance waiver.
3. Diagnose failed external restoration logs, version any repair, verify restored
   complete state/camera/first RGB-loss/buffers and continuation; separately validate
   training-only teacher contexts before external causal fits.
4. Freeze one discovery-supported claim, competing explanations, conditions,
   predictions, falsifiers, exact contrast family and uncertainty/precision plan.
   If no defensible explanation survives, route to scoped/inconclusive B6 synthesis.
5. Only then reduce b4_draft/CANDIDATE_MATRIX.json (180-row superset, NOT RELEASED)
   into a claim-specific exact matrix, freeze inputs/source/probes and actual-runtime
   budget, and apply existing B4 scientific release gates. Include spatial nulls
   if claiming targeting beyond scalar thresholds. Aggregate seeds within scenes;
   views are not independent units. No null/equivalence claim from nonsignificance.
6. Eligible B5 transfer follows supported confirmation; final B6 includes all
   metrics/conflicts/failures/costs, novelty review, reproducible analysis and a
   manuscript or explicit gap report. No guaranteed publication or acceptance.

---

## Preserved historical instructions and execution record

# Current publication work — 13 November 2026

This section supersedes inconsistent historical phase tables below. Historical
specifications and evidence remain immutable. Understanding is primary.

Core44: all 44 endpoints validated including one preserved recovery. Attention
comparison: 15/16 validated; seed42 C11 aligned failed before training due to an
existing partial output directory. Recover only that row into a new directory.
The old attention numerical gate remains failed; Adam replay explains its sparse
scale discrepancy but does not waive it. No independent confirmation is released.

Ordered work:
1. Complete missing attention endpoint; audit all 16 with explicit original and
   recovery job provenance. Keep mean/tail/secondary metric conflicts.
2. Implement same-process numerical diagnostic: restore identical state, clone
   optimizer/RNG/buffers, reuse identical saved gradients across policies and
   compare updates before growth. Separately test actual policy hooks on identical
   inputs and verify no parameter/gradient mutation before the growth callback.
   This checks harness isolation; it cannot erase independent-run jitter.
3. Write explanation-selection decision using complete discovery: candidate,
   alternatives, predicted contrasts, falsifiers, practical margins and novelty.
   Seed instability is a competing explanation. No stable explanation means B6
   scoped/inconclusive synthesis, not automatic large confirmation.
4. Before any fresh outcomes, freeze a revised B4 matrix and analysis. Remove C01;
   retain route controls C00/C10/C11/CS and native practical context. Include
   aligned/permuted/uniform/error-only threshold policies needed for the selected
   spatial-targeting claim; avoid unnecessary full crossing. Specify exact rows,
   GPU budget, precision limits and scientific gates before submission. Six scenes
   and seeds42/43 remain the independent panel; audit prefixes/teacher/data first.
5. B4 primary causal contrast for a spatial claim is the policy-by-guidance
   interaction, not only C11-C00 within a policy. Permutation preserves the
   threshold histogram; uniform preserves its mean on the observed population.
   These are adaptive policy effects, not fixed-population mediation estimates.
   Log manipulation invariants throughout training. Aggregate seeds within scene;
   views are correlated. Equivalence requires intervals within prescribed margins,
   not nonsignificance. Reversal needs benefit and harm supported separately.
6. Fixed GT-defined building/region masks may supply secondary localization.
   Freeze masks blind to treatment renders, compare identical crops across arms,
   retain full-view primary scores, and do not compare crop score levels to full
   image score levels as evidence of improvement.
7. B5 retains separate implementation/objective transfer panels after a supported
   claim. Rewrite obsolete C01-based sizes and budgets before release. Freeze
   choices before fresh results; do not select transfers from favorable outcomes.
8. B6 produces claim/evidence table, reproducible analysis, all failures and costs,
   novelty update and manuscript or explicit gap report. Publication requires new,
   useful independently supported knowledge. Current publication goal is unmet.

Operational maximum: 16 total project GPUs, prefer ml_at_uva, frozen A6000 paired
comparisons. No new confirmation fits authorized by this amendment alone: advance
only through the existing scientific gates. Retain all accounting; superseded
one-hour fit estimates are not valid budgets for new waves.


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

> **Execution request, 7 November 2026:** The user approved the recommended
> sequencing and requested continued work through eligible gates, permitting
> subagents. Understanding remains primary. The master is advancing B1 with
> bounded parallel workers; B2–B6 remain gated. The current overall and phase
> budgets remain unchanged. See `b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md`
> in the active study base for the detailed order and archived root documents.

> **External data gate amendment, 7 November 2026:** Fix the six confirmation
> scene identities and split candidates in B1. Complete detailed external
> scene loader/mask/teacher/calibration/camera/byte checks in a written CPU gate
> before B4 correctness or fits; failure is a data gap. The t02/t04 B2/B3 gates,
> claim freeze, phase budgets and independent-confirmation requirement persist.

> **Historical cost accounting, 7 November 2026:** Four old 30k feature fits
> each allocated one GPU for 11:42–12:42, per Slurm accounting. These old
> configurations are not measurements of the proposed B2 path and do not
> establish its runtime or utilization. See `b1_master_20261107_v2/
> HISTORICAL_FEATURE_ACCOUNTING.json` in the active base. The one-hour-per-fit
> limit remains a significant feasibility risk requiring the gated new probe.

> **B1 continuation, 7 November 2026:** Historical guide hashes and IDs pass
> for 85 t02/255 t04 files; 16 controlled-arm B2 CPU constructors pass with
> trainer setup blocked. A deeper discovery-input CPU audit initially failed on
> legitimate split-to-canonical symlinks, then a versioned recovery passed RGB,
> token and recorded context checks for both captures. Preserve both jobs and
> the noted test-lock modification during recovery. New map and 5M guard
> candidates passed CPU tests only; neither actual trainer nor GPU is verified.
> Six external scene/split identities have been fixed prospectively. B1 remains
> IN_PROGRESS; B2–B6 remain NOT_RELEASED. See active base
> `b1_master_20261107_v2/B1_PROGRESS_LEDGER.md` for receipts and open work.

> **B1 continuation, 7 November 2026 (later):** CPU job 22625781 passed all
> 48 planned repeat-specific configuration/output-contract checks. Subsequent
> setup-hook and calibration-provider source versions are not covered by that
> receipt and remain under review. Separate CPU probes found and preserved a
> provider import collision, corrected trainer-step ordering in candidate code,
> and a lazy-teacher checkpoint-load requirement. B1 remains IN_PROGRESS;
> no scientific or GPU job has been released and the paper goal remains unmet.

> **B1 stop and B6 synthesis, 7 November 2026:** The master discovered that
> two B1 CPU infrastructure recoveries exceeded PLAN's one-per-phase limit.
> Both failures and recoveries are preserved; no new GPU work or scientific
> results were produced. B1 is INFRASTRUCTURE_OR_DATA_GAP, B2–B5 remain
> NOT_RELEASED, and the main-conference goal is unmet. See the active base's
> `b1_master_20261107_v2/RECOVERY_CAP_DEVIATION_20261107.md` and
> `B6_GAP_REPORT_20261107.md`. A prospective amendment draft is for user review
> only and grants no authority; no further recovery under the unchanged plan.

> **User-directed GPU diagnostic, 7 November 2026:** The user explicitly
> directed submission of a GPU test, superseding the previous stop for this
> bounded diagnostic. The master prepared a synthetic real-gsplat route probe
> in `gpu_route_diagnostic_20261107_v1/`, one A6000 for at most 20 minutes,
> charged to the existing B2 correctness and overall caps. B1 is not PASS;
> scientific fits/held-out scoring remain gated. This is not an implicit change
> to seeds, study endpoints, fit caps or a promise of publication. Preserve
> the recovery-rule deviation and all prior failures.

> **User-directed GPU diagnostic result, 7 November 2026:** Job 22632696 failed
> before rasterization because ninja was not on PATH. Versioned recovery
> 22632806 COMPLETED 0:0 on NVIDIA RTX A6000. All five route selectors passed
> same-state tests using the actual gsplat rasterizer and a synthetic proxy
> feature objective. This did not run the FSGR trainer, VGGT teacher, restored
> state, growth callback or held-out metrics. The two allocations consumed 999
> GPU-seconds (0.2775 GPU-hours), charged against B2 correctness and overall
> caps; recovery allowance for B2 is consumed. The runtime included CUDA build
> and is not a fit-time estimate. See `gpu_route_diagnostic_20261107_v2/
> FINAL_RECEIPT_22632806.json` under the active base. B1 is not PASS; scientific
> phases and the t02/t04 improvement evaluation remain NOT_RELEASED.

> **User override, 7 November 2026:** B1's recovery limit is waived and the
> 1 GPU-hour fit gate is removed. Preserve past failures and the deviation.
> C01 is removed; shifted maps are deferred. CS is revised to match global
> absolute-gradient energy and map-on is mean-centered. A CPU audit replacement
> and t02 seed-42 real-trainer correctness diagnostic are authorized. Cached
> teacher targets may replace live targets only after appropriate equivalence
> checks. Later scientific discovery remains subject to its correctness and
> scientific gates; the changed matrix and controls need new frozen specs.

> **User map reversal, 7 November 2026:** Map-on uses the historical threshold
> tau/(1 + 0.25 * mean priority), superseding the centered-map override. This
> policy combines spatial targeting and a threshold shift. The map-off smoke
> remains pending; no real-trainer result or scientific release is implied.

> **32-fit core wave, 7 November 2026:** Draft the user's 24 map-off + eight
> aligned-map cases as specified in current PLAN; secondary rows remain separate.
> C01 is removed and shifted-map deferred. Initial data/control preparation and
> proxy GPU check are complete in their stated scope; real-trainer parity,
> aligned-map integration, checkpoint/metrics correctness and release remain
> in progress. The core wave does not replicate map-on across seeds or repeat
> execution and cannot alone support those claims. User asked for GPU limits;
> the two-project-GPU rule remains in effect pending explicit authorization.

> **44-fit and concurrency override, 7 November 2026:** User authorizes up to
> 16 project GPUs globally and defines a 44-fit core: 24 map-off, 16 aligned,
> and four native/sham execution repeats. Prior 32-fit design is superseded.
> The map-on one-step and synthetic serializer tests pass in their limited
> scope. Real numerical parity, integrated teacher-free restore/metrics, and
> final scientific release are outstanding; no discovery fit is queued.

> **Core44 submitted, 7 November 2026:** Following the user's auto-launch
> authorization, numeric parity and the actual merged-worker one-step training,
> checkpoint, separate-process five-view validation/metric diagnostic passed.
> Array 22644544 was submitted under ml_at_uva at global maximum 16 GPUs. It is
> a discovery experiment, not independent confirmation or a publication result.
> All jobs/failures/metrics require terminal audit; see current PLAN and handoff.

> **B4 preparation, 7 November 2026:** The six-scene fixed-split loader and
> image/camera dimension audit and proportional-intrinsics check passed their
> stated CPU scope. Train/truck dimension mismatch is addressed by a declared
> scale-only convention; unknown upstream pixel-origin/crop remain disclosed.
> Twelve B4 native prefix jobs are drafted, not submitted; B4 remains gated.

> **B4 prefixes authorized, 7 November 2026:** User authorized 12 unguided
> step1000 external-scene prefixes, %2; discovery throttle set to %14 so the
> combined maximum remains 16 project GPUs. All six CPU datamanager batch
> diagnostics passed, with CPU pin-memory bypass and provenance limits. Prefix
> completion, independent restore and B4 scientific confirmation remain open.

> **Discovery review and user-authorized explanation test, 10 November 2026:**
> Core44 terminal audit 22652190 validated 43 endpoints; row42 failed before
> training with FileExistsError. User explicitly requests that failed row be
> rerun and an attention explanation be tested. Recovery 22766008 uses the
> frozen original worker/inputs/settings with a new output directory; the
> original failure remains in the immutable discovery audit. New evidence is in
> `discovery_recovery_20261110_v1/`; its collector preserves both attempts.
> Discovery supports t04 map-off harm at both seeds, but the map-on reversal
> remains one-seed until recovery. Native/sham repeats and secondary metrics
> remain conflicting. B4 confirmation is not released by this review.
> Eight bounded diagnostic probes (t04 seed42, C00/C11, aligned/permuted/uniform/
> error-only thresholds) are frozen in `attention_explanation_20261110_v1/`.
> New nulls preserve the observed-population mean actual threshold at each event;
> permutation additionally preserves the threshold histogram. No count/capacity
> claim follows. CPU invariants passed; real-trainer 1001..1100 array 22766135
> is submitted at %4, audit 22766138 afterany. New scope ceiling is16 GPU-hours
> for eight2h probes, coordinated with recovery under global16. No full new
> attention-fit batch or B4 outcomes are yet released. Next action: review
> restoration, first-step tensor parity and actual step1100 mask manipulation,
> then freeze/release any eligible endpoint test within a reconciled budget.
> VGGT Table5 is an architecture ablation, not evidence for the utility of an
> extracted attention map as a Gaussian growth policy. The proposed null is
> scoped to that downstream policy; no general attention-uselessness claim.

> **Attention probe audit, 10 November 2026:** All eight 22766135 workers and
> collector 22766138 completed, but PROBE_AUDIT.json is FAIL_OR_GAP: three of
> 120 first-step tensor comparisons fail the frozen max_abs_diff<1e-4 limit.
> They are C00 aligned versus each null, updated log-scales, max1.84536e-4.
> In aligned/permuted, two of358248 scale entries exceed the limit; mean
> difference1.626e-9. All gradient comparisons are below3.54e-8 and C11 updated
> parameters below3.845e-5. These observations do not waive the gate. All eight
> actual step1100 callbacks ran; threshold invariants and candidate manipulations
> passed and split/clone counts changed. CPU diagnostic22767124 replays Adam
> from the original prefix with saved first-step gradients to investigate small
> gradients/optimizer amplification. It is read-only, not a numerical-gate pass.
> Full attention endpoint fits remain unreleased. Recovery22766008 is running.

> **User-authorized attention quality comparison, 10 November 2026:** Frozen
> parity disposition is recorded at `attention_full_20261110_v1/PARITY_DISPOSITION.md`.
> Adam replays the two sparse near-zero-gradient C00 scale differences; the
> independent-run max-abs 1e-4 gate remains FAILED without tolerance change.
> User then directed the three tasks to proceed. Full array 22788243 is staged
> and submitted: t04, seeds42/43, C00/C11, aligned/permuted/uniform/error-only
> threshold policies, 16 fits at throttle15. With the authorized recovery GPU
> 22766008, total concurrency is <=16. The new frozen audit 22788312 checks each
> receipt/checkpoint/sidecar/view/metric and computes per-seed descriptive
> C11-C00 effects and interactions against aligned. Runs use a fresh output root;
> core44 sources, checkpoints and outputs remain immutable. The comparison tests
> growth-priority policy on one campus capture, not VGGT architecture attention.
> No new B4 confirmation fits released. Recovery and quality array are running/
> pending as recorded by Slurm; preserve all failures and the parity limitation.

> **Attention fit launch repair, 12 November 2026:** Original array22788243
> failed all16 rows before training because Slurm retained the pre-edit script
> with cwd at the core worker directory; the Python process could not find
> `full_worker.py`. No endpoint fit from that attempt exists. The derived audit
> `ATTENTION_QUALITY_AUDIT.json` preserves this infrastructure failure. Corrected
> frozen source was submitted as array22913908, throttle16 after core recovery
> freed its GPU; dependent audit22913909 writes separate
> `ATTENTION_QUALITY_AUDIT_RETRY.json`. The fixed script changes cwd to the
> versioned attention study directory before source lock and worker invocation.
> Check logs and receipts before interpreting any quality outputs.
> Core row42 recovery job22766008 and collector22766173 completed: the derived
> audit `discovery_recovery_20261110_v1/RECOVERED_DISCOVERY_AUDIT.json` now has
> all44 validated endpoints with one preserved infrastructure recovery. On t04,
> the C11-C00 mean DreamSim contrast is harmful with Map Off at both seeds
> (+0.0500,+0.0303) and beneficial with Aligned Map at both seeds
> (-0.0465,-0.0293). C11-C10 changes similarly (+0.0344,+0.0529 off;
> -0.0130,-0.0235 aligned). These are two-seed, single-capture discovery signs;
> aligned Map still combines spatial priorities with a historical threshold
> shift. No B4 release follows.


> **Completed attention audit, 15 November 2026:** Recovery22956570 and audit22956640 completed; publication_revision_20261113_v1/RECOVERED_ATTENTION_AUDIT.json validates all16 endpoints. C11-C00 mean effects for aligned are +.04235,+.01787 at seeds42/43 (harm), contradicting original core44 aligned benefits. Permuted interactions versus aligned are -.06572,-.01179; uniform -.01126,-.09931. These two-seed descriptive policy interactions require execution-repeat/source reconciliation and independent confirmation; no attention-uselessness or general benefit claim. Independent prefix restoration array22967151 failed all12 tasks; inspect logs before recovery or B4 release. Original failure/parity evidence remains preserved.


> **Execution direction,16 November2026:** Proceed with five-step mechanism
> sequence independently of seed43 repeat. Bounded diagnostic specs frozen at
> mechanism_probes_20261116_v1/: two1001..1100 C10/C11 probes23019543,
> max4GPUh, save common-state threshold alternatives and growth gradients.
> Frozen analyzer measures relative5% threshold proximity, candidate rates and
> pairwise selection differences; no tuning or regional/lineage inference.
> Repaired external restore23019544 runs one scene/seed first, max.5GPUh,
> preserving failed22967151. Full independent confirmation remains gated on
> correctness, a supported claim/predictions/falsifiers, exact matrix and budget.
> The seed43 repeat is supporting evidence, not a dependency for this sequence.


> Restoration update: all12 external prefixes PASS_EXACT_RESTORE_FORWARD; see confirmation_restore_20261116_v2/COMPLETION.json. This supersedes pending/failed-current-restore status, preserving old failures. Teacher/context and actual feature-trainer continuation remain open; scientific confirmation is not released. Next: complete aligned harness reconciliation, define measurable mechanism/falsifiers, audit teacher inputs and stage bounded external feature-trainer correctness. Seed43 repeat is not a dependency.


> **Continuation16November2026:** All12 native prefix restoration checks pass.
> Train-only four-view context membership audit passes all6 scenes at
> external_feature_check_20261116_v2/CONTEXT_AUDIT.json (no teacher extraction
> claim). External live-Fsgr one-step correctness job23021889 submitted for
> playroom seed42 first; remaining scenes await this check. Scope deliberately
> excludes route adapter and actual attention-map extraction. Budget30min per
> scene,3GPUh for6; source v1 empty interrupted directory preserved.
> Aligned callback equivalence array23021903 (C00,C11,t04seed42) clones actual
> pre-growth parameters/optimizer/state and replays historical vs instrumented
> callback with identical RNG; max4GPUh total. This tests growth-callback identity,
> not all-step accumulation equivalence. No new full fits or B4 outcomes released.


> **Diagnostic results16November2026:** Aligned callback equivalence23021903
> passed exactly for C00/C11 at step1100:6 parameter groups,6 optimizer groups,
> 9 strategy entries and ending RNG. Does not prove preceding accumulation or
> complete trajectories equivalent. External feature check23021889 failed in
> AFTER_TRAIN_ITERATION ADC with CPU strategy buffers vs CUDA gradients. This
> narrows all12 prior restore passes to values/first forward, not continuation.
> Versioned v3 recovery23022745 moves only strategy tensors to model device after
> digest checks, separate output root; original failure preserved. No B4 release.


> External live-feature recovery23022745 PASS_LIVE_FEATURE_STEP_ONLY for playroom seed42: actual step1001 including ADC accumulation, frozen teacher, finite feature objective, nonzero gradients in all6 Gaussian groups. Scope excludes route adapter/four-view map/heldout scoring. Remaining five seed42 scenes submitted as23022779 with no array throttle, same frozen v3 worker and existing budget. Full integration and scientific confirmation remain gated.


> **Completion16November2026:** External live-feature checks23022745 and
> 23022779 all6 seed42 scenes PASS_LIVE_FEATURE_STEP_ONLY: finite losses, frozen
> teacher, nonzero gradients in all6 Gaussian groups, actual step1001 continuation.
> Scope still excludes selective route adapter and four-view attention maps.
> Seed43 permuted repeat23010867 both COMPLETED; training/scoring receipts present.
> Preliminary repeated C11-C00: DreamSim+.040909 (original+.006083),
> PSNR-.3147dB,SSIM+.000869,LPIPS+.021704. Original PSNR/LPIPS benefits do not
> repeat. Full repeat endpoint hash audit still required before final validation.
> No independent confirmation outcomes or publication-ready causal mechanism.

> **Refinement correctness update21November2026:** All6 smoke23292163
> completed0:0,610allocated GPU seconds total. SMOKE_AUDIT passes operation,
> optimizer and first-step max_abs<1e-4 checks; clone compensation exercised
> on2073(t02) and843(t04) primitives. Initial smoke scoring used a new trainer
> in the same process, so separate fresh-process evaluation23292414 is running/
> pending. CPU gate23292440 afterany inspects all fresh receipts, source locks
> and accounting before submitting12 endpoints; no quality-based release.
> Full endpoints are not yet submitted at this note. Each full task includes
> training, fresh-process evaluation and fixed3x3 scores within2h. CPU collector
> follows any full-array termination and preserves failures. No new reruns/seeds.

> All6 fresh-process evaluations23292414 completed0:0; receipts and
> FRESH_EVALUATION_AUDIT.json pass. CPU release gate23292440 pending scheduler
> at this update. Read FULL_SUBMITTED.json/COLLECTOR_SUBMITTED.json for any later
> automatic launch. No endpoint quality result is available at this update.

> **Specific failure-view direction21November2026:** User requests named t02/t04
> failure cases. `20261121_failure_view_register_v1/` records all20validation
> views and27fixed regions from historical native/reference only, including
>3lower-damage controls. AI symptom observations, not causal/human labels.
> Registered after fit launch; secondary discovery, original analyses unchanged.
> Scorer23293553 afterany:23292601 evaluates every ROI across every valid arm/seed
> with max0.25GPUh; total scope ceiling24.501GPUh remains within26GPUh.
> Full12array23292600 running; no extra training or test-view exposure.

> **Material novelty correction21November2026:** GaussFlaw/GeoCritic
> (arXiv2611.02767,posted2November2026) was missed in the earlier review.
> Primary text verifies8class artifact localization/classification and targeted
> densification,attribute correction,outlier pruning with fixed-region metrics.
> Generic classify-localize-refine novelty is therefore not supported. Record:
> `20261121_diagnostic_priorwork_update_v1/NOVELTY_CORRECTION.json`.
> Vis4GS also offers primitive-linked diagnostic scores. Existing authorized
> t02/t04 component tests remain scoped discovery; no jobs altered by this note.


## GeoCritic t02/t04 test request —21 November2026

User authorizes testing GeoCritic on t02/t04. Availability audit and20-view/27-region input preparation are recorded in `local_artifacts/fsgr_research/20261121_geocritic_t02_t04_v1`. Status OFFICIAL_ASSET_GAP: no official implementation or trained checkpoint located; no GeoCritic GPU jobs submitted. Existing AI region observations are not class ground truth. Next eligible action: obtain official assets, verify provenance and freeze exact inference specification before execution. Refinement compatibility and resources require their own gate. Existing component comparison remains separate; publication goal unmet.
