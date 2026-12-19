# Paper 2 plan: when feature guidance helps or harms

Master design v1, 6 November 2026. Owner: master, single session.
Question: **Under what conditions does feature guidance change from helping to
harming unseen-view quality, and which interaction in training causes that change?**

Main-conference publication is the primary objective. A winning new method is
optional; a novel, controlled, useful and independently confirmed explanation
is required. The present request authorizes the redesign and literature check.
No new scientific job is released by this document. On a subsequent execution
instruction, proceed through passing gates without repeated routine permission.

## Current decision and historical boundary

B0 is COMPLETE with CONDITIONAL_GO_TO_FEASIBILITY. See
`github/jhapl-nerf/papers/paper2/FSGR_BENEFIT_HARM_NOVELTY_20261106.md`.
Known loss-to-growth coupling, ordinary variation, gradient conflict, or a new
control combination alone would not meet the publication target. The exact
benefit/harm mechanism remains unestablished. B1 is READY_CPU; B2–B6 are
NOT_RELEASED, with B6 available as terminal synthesis when execution ends.

Active base: `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/`.
The prior roots are preserved under the path in `b0/ROOT_ARCHIVE.json`.
The U1–U6 allocation/alignment design is SUPERSEDED, including its release
matrices and unfinished candidate specifications. Its outputs remain immutable.
R0–R5/JRTG remains terminal NO_GO. AUTH-94 is preserved discovery evidence.
Paper 1, camera-error recovery, structure preservation and sparse-view method
alternatives remain inactive. No old budget or unused allowance releases work.

## Research scope and competing explanations

Start with a bounded component interaction: a feature objective can affect
continuous Gaussian parameters and the gradient statistics used for growth.
An explicit attention-based growth policy may change the net benefit of those
two routes. This is a hypothesis, not a finding about all historical FSGR runs.

Separate four kinds of inconsistency: repeated-execution differences at one
seed; seed differences; changes of effect across scenes or component settings;
and conflicts across metrics/protocols. Do not pool reconstruction-includes-target
results with held-out results. The two campus captures are one site.

Competing explanations are native stochastic sensitivity, wrapper/extra-graph
effects, global gradient scale, known gradient aggregation behavior, continuous
objective conflict, direct feature-to-ADC effects, and interactions with explicit
map guidance. Logs can suggest a cause; only valid interventions support a
causal policy comparison. No claim of semantics or geometry from image metrics.

The first operational meaning of "when" is a known training configuration:
explicit map-based growth off versus on. This is useful for composing guidance
components. It is not a predictor of arbitrary unseen scenes. No classifier,
scene subgroup search, new teacher, hyperparameter sweep or remedy search is
included. If this specific interaction is uninformative, synthesize and stop.

## Core intervention and controls

Let Lr be the fixed photometric objective and Lf the frozen feature objective.
At a common state, parameter switch p selects grad(Lr + p*beta*Lf).
ADC switch a selects statistics computed from Lr + a*beta*Lf.
All controlled arms execute the same feature and extra-gradient computations.

| Arm | Applied parameter gradient | Direct ADC gradient source | Role |
|---|---|---|---|
| N | Photometric | Actual native implementation | Native reference, not renamed disabled FSGR |
| Z | Photometric | Wrapper's native-equivalent path | Wrapper control without live feature graph |
| C00 | Photometric | Photometric | Live-graph, computation-matched sham |
| C10 | Photometric + feature | Photometric | Remove direct feature contribution to ADC |
| C01 | Photometric | Photometric + feature | ADC-only diagnostic intervention |
| C11 | Photometric + feature | Photometric + feature | Ordinary coupled feature policy |
| CS | Photometric + feature | Globally rescaled photometric | Scalar-magnitude alternative to C11 |

For CS, on the same rendered training view, compute a single scalar k as the
ratio of L2 norms of the combined and photometric projected-gradient vectors
over the same visible candidates. Supply k*g_r to the native ADC statistic,
while applying the same parameter gradient as C11. If both norms are zero,
use k=1; if only the denominator is zero, fail that correctness case explicitly.
No outcome-based clipping or per-primitive scaling. This is a magnitude control,
not a matched-population method. B1 must pin how this operates before native
absolute-value accumulation, normalization, clipping and callback execution.
If the backend cannot implement the proposed statistic faithfully, stop for an
implementation gap; do not substitute norms of sums for sums of absolute values.

Map context m is off (0), aligned attention-times-error (1), or shifted (S).
Map choice is applied in the same order to all relevant route arms. The shifted
map preserves the final attention-map histogram and is displaced after crop/
resize, before multiplying by current error. It is a discovery control only.
The map's error factor is recomputed from each branch's current training render;
resulting differences are part of the dynamic policy, not an unnoticed constant.

At a restored state, C10/C11/CS must have identical applied parameter gradients,
and C00/C01 must have identical applied parameter gradients, within predeclared
numerical tolerances. C00/C10 share the photometric ADC rule at that state;
C01/C11 share the combined rule. Verify intended nonzero changes as well.
Once fields differ, later gradients and selection masks may legitimately differ.
No optimizer, scaler, RNG or statistic mutation is permitted during extraction.

Removing a direct feature contribution to ADC does not remove all indirect
effects on allocation: changed parameters affect future RGB gradients, opacity
and visibility. These comparisons identify controlled policy effects. They do
not identify natural direct/indirect effects or percentages of explained variance.
Counts and cost are outcomes. No claim beyond equal count/capacity is licensed.
Such a claim would require a new prospective typed-event design, not regression
on observed final counts. Historical replay/quota tooling is not a prerequisite
for this core design and is not evidence that these new controls work.

## Common protocol and inference

- Discovery: existing t02/t04 validation, with the exact historical camera,
  initialization and exposure recipe documented. These are not fresh test scenes.
  A frozen native step-1000 prefix is shared across the paired arms for each seed;
  interventions start at step 1001 and end at step 29999. Repeats restore the same
  complete state. These are late-onset studies, not replicas of every old recipe.
- Primary FSGR objective is the existing VGGT matched-live-token objective:
  mean cosine distance plus token MSE, beta=1e-5. Explicit map strength=0.25.
  These values are provisional identities of existing recipes, not tuned here.
  B1 must verify their exact definitions and freeze before outcomes. If materially
  incompatible, amend the design before fits; do not quietly change objective.
- Saliency-weighted RGB loss and Gaussian dropout are off in the new factorial.
  C11 with map on is a two-component FSGR diagnostic recipe, not historical full
  FSGR. Historical three-component effects remain unexplained unless separately
  supported. No full-FSGR superiority claim follows from this factorial.
- Teacher weights/layers/contexts, crop/resize, mask/background, normalization,
  native photometry, camera policy, optimizer/scaler and callbacks are pinned.
  Teacher context and fitting exclude held-out RGB. Record renderer-training,
  teacher-context and SfM/calibration exposures separately. Official all-image
  SfM must be disclosed as target-assisted calibration, not pure train-only SfM.
- Confirmation uses six fresh scenes: bicycle/garden/room (Mip-NeRF360),
  train/truck (Tanks & Temples), playroom (Deep Blending). Use standard SfM
  initialization and frozen provisional spatial-FPS split candidates only after
  B1 validates them. Train/truck camera scaling and exposure locks remain open.
  Missing data/invalid calibration is a gap, not a negative scientific result.
- Primary endpoint: per-run mean held-out DreamSim, lower better. Retain
  PSNR/SSIM/LPIPS, per-view changes, worst-20%-view DreamSim, counts, timing,
  memory and failures. Margins: 0.005 mean and 0.010 tail, engineering tolerances
  rather than human perceptual thresholds. Conflicting metrics stay visible.
- Log pre/post-event counts, gradient provenance/magnitudes, selections, ancestry,
  camera order and compute costs. Treat statistics from after treatment as
  descriptive; never classify scenes post hoc with their test outcomes.
- Report native/wrapper/sham differences and within-seed repeats separately from
  seed and scene effects. Aggregate seeds/repeats within scene before equal-scene
  means. Views are correlated observations, not independent experimental units.
  Six scenes and two seeds are bounded evidence, not a power guarantee.

For mean loss Y_pa,m define guidance effect E_m = Y_11,m - Y_00,m.
The primary condition interaction is D = E_1 - E_0. Negative E means benefit.
Route contrast R_m = Y_11,m - Y_10,m tests direct feature-to-ADC involvement
conditional on parameter guidance. K_m = Y_11,m - Y_S,m compares selective
combined gradients with the global-magnitude control. Also report the full
factorial interaction Y_11,m - Y_10,m - Y_01,m + Y_00,m descriptively.

After B3 and before fresh outcomes, freeze direction and the claim type for the
five-contrast confirmatory family: D, E_0, E_1, R_1, K_1. The mechanism context
is aligned-map growth (m=1), fixed here before discovery. Use simultaneous 95%
coverage for that family (default Bonferroni
99% paired scene-level t intervals, df=5; assumptions and leave-one-scene/
dataset sensitivity disclosed). Choose any different interval estimator in
B1, before B2 outcomes, and record why. Do not select a favorable estimator.
Small-n normality limitations remain; a p-value is not a robustness guarantee.

Directional support needs an interval excluding zero in the frozen direction
and an estimate reaching its predeclared practical margin. Exact sign reversal
additionally needs E_0 and E_1 supported on opposite sides of zero, with both
magnitudes >=0.005. Significant D with both E negative is differing benefit,
not reversal. A supported absence needs intervals wholly within the stated
equivalence bounds. Do not change a failed headline using secondary metrics.
Do not make a blanket scene-universal claim; show all scenes and uncertainty.

## B0 — redesign and focused novelty review

CPU/read-only, zero GPU hours. Archive roots; pin existing evidence; retrieve
closest papers; compare precise claims; write publication assessment and plan.
Done in this session: source archive, review, new phase/matrix design and current
root documents. Result CONDITIONAL_GO_TO_FEASIBILITY, not novelty clearance of
an unobserved result. Current scheduler shows only unrelated interactive job
22570563; queue/accounting receipts are in b0. No job submitted or cancelled.

## B1 — evidence reconciliation, source/data audit and child-spec freeze

CPU phase, zero GPU hours. On execution, first classify all AUTH-94 contrasts
by protocol, capture, seed, repetition and component. Reuse valid endpoints;
do not refit to recreate old plots. State which anomalies the new factorial can
and cannot explain. Preserve R2/R3 and the old U1 failures/recoveries.

Audit exact feature/ADC code routes, native/wrapper differences, CS feasibility,
teacher weights and training-only contexts. Reuse old CPU-tested candidates only
after inspecting them; they have no actual-GPU release receipt. Pin new sources
and environments including dependency versions; dirty Git HEAD is insufficient.
Inspect closest official code for Drop-In, Perceptual-GS, FreGS/AD-GS and the
second engine as available; record unavailable code explicitly. Do not label an
adapted objective experiment an official method reproduction.

Finish six-scene camera/mask/exposure audits and lock IDs/hashes without fitting
or viewing fresh test outputs. Verify source-input reachability and actual guide
coverage, not just a successful process exit. Freeze all B2/B3 configurations,
row-level identities, tolerances, analysis scripts and DAG before outcomes.
Freeze B4/B5 data, recipes and transfer choices now; only headline/direction
are selected after discovery. B5's alternate objective is additive LPIPS-Alex
with frozen weights. B1 freezes one training-only coefficient calibration:
use the ratio of median rendered-RGB gradient norms for beta*VGGT loss and
unweighted LPIPS loss, measured on eight predetermined training views per
capture from the seed 42 common prefixes. B1 locks view IDs and zero/nonfinite
failure handling. B2's GPU correctness/preparation allowance performs this
calibration and freezes the coefficient before any B2 scientific outcomes.
There is no calibration sweep or LPIPS-objective quality fit. This is a
diagnostic objective, not WD-R.
LPIPS remains a disclosed training-aligned secondary metric in that panel;
DreamSim is the primary endpoint and is never optimized.

Second engine candidate: independently written standalone 3DGS density code
already inventoried in old U1. Verify independence of density policy and record
shared renderer dependencies. If unavailable/incompatible, report the gap;
no quality-based engine substitution. B5 tests implementation and objective
transfer in separate panels, so their changes are not confounded.

Required: EVIDENCE_INDEX, SOURCE_LOCK, DATA_LOCK, EXPOSURE_MATRIX, CONTRASTS,
B2_SPEC/B3_SPEC and provisional B4/B5 specs, CPU correctness receipts, planned
task ledger and B1_DECISION. B1 PASS means implementable, nonredundant experiment
and valid inputs. It permits B2 correctness probes only after execution is
authorized. CPU tests are not a GPU equivalence receipt.

## B2 — route discovery and numerical controls

48 final fits: two captures x seeds 42/43 x two execution repeats x six arms
N/Z/C00/C10/C01/C11, all map-off. Up to eight short correctness probes and
shared prefix/teacher preparation: 4 GPU hours. Final-fit ceiling: 48 hours,
including scoring. Phase ceiling: 52 hours.

Check complete restoration and first RGB/photometric loss, teacher freeze,
nonzero feature signals, zero applied feature signal in C00/C01, gradient
parities, statistic identities, RNG/camera behavior, masks and resource guards.
Then one CPU release gate opens the fixed fit array. No native/zero-feature
wrapper relabeling and no favorable-run selection.

Report N-Z, Z-C00, all four route contrasts, repeats and all failures.
If a harness effect cannot be isolated, stop at B6. A valid but weak map-off
effect does not alone close B3, which tests the predeclared map interaction.
Do not add another objective/weight to make B2 look promising.

## B3 — condition interaction and scalar alternative

40 final fits: two captures x seeds 42/43 x two map contexts (aligned/shifted)
x five arms C00/C10/C01/C11/CS, one repeat each. Map-off route results reuse B2
repeat averages. CS map-off is absent from discovery and must not be invented
from a regression; confirmation includes CS in both eligible contexts.
Up to four probes/shared preparation: 4 hours. Phase ceiling: 44 hours.

Check map placement, histogram and nonconstant content, actual selection
changes, and CS vector-scale/statistic behavior. At common diagnostic snapshots
record vector alignment, gradient magnitudes and native threshold distances;
these are mechanism readouts, not fitted test-scene classifiers. No full-history
replay or equal-count fork is required for this route-policy claim.

Gate to B4: a specific discovery-supported boundary and route explanation,
meaningful relative to nuisance controls and engineering margins, with a
written falsifier and literature distinction. No significance claim from two
campus captures. An isolated favorable seed is insufficient. If aligned-map
composition produces no distinguishable conditional mechanism, or the result
only restates global loss scaling/noise, stop. Shifted maps cannot be promoted
to the favorable final condition. Record signs, magnitudes, all exceptions and
why the explanation is informative before opening independent outcomes.

Freeze the five-contrast family and exact directional, reversal or bounded-null
headline. A null headline must reject a specific scientifically meaningful
expectation precisely; a generic "no significant effect" is not eligible.
Re-audit novelty against closest papers and code using the actual claim.

## B4 — independent confirmation

132 final fits: six scenes x seeds 42/43 x eleven arms: five controlled routes
(C00/C10/C01/C11/CS) in each of map-off/aligned, plus actual native N map-off.
Strong SfM initialization, all recipes locked before outputs. No extra seeds,
best checkpoints, post-hoc subgroups or reporting-test tuning. Eight probes and
shared preparation: 6 hours. Phase ceiling: 138 hours.

Confirm D and the required mechanism contrasts using the frozen family and
scene-level inference. Native is retained as practical context; improvement
over C00 alone does not establish improvement over native. Preserve all counts,
timing and other metrics. Scalar control failure limits selective-gradient
claims. Counts are allowed to differ and cannot establish identity-only effects.

B4 PASS requires the predeclared held-out explanation and practical consequence
to survive. If the effect depends only on old random initialization, report
that limitation; do not change strong initialization to rescue it. Unsupported
or imprecise claims go to B6. Fresh test results cannot choose B5 conditions.

## B5 — transfer in two separate panels

80 final fits. Each panel: bicycle/train x seeds 42/43 x two contexts (off/aligned)
x five controlled arms =40. Panel A changes only the implementation, retaining
the original VGGT feature objective. Panel B retains the reference implementation
and changes only the feature objective to B1-frozen LPIPS-Alex. Context maps stay
the same in both panels. Four probes/preparation: 4 hours. Phase ceiling: 84 hours.

Use the same frozen contrasts and scope. Two reused scenes cannot support a
new broad scene-population significance claim: report effects per scene/seed,
their direction and practical magnitude, and explicit transfer limitations.
Support for both panels strengthens a cross-implementation/objective boundary;
a practical opposite effect narrows/refutes that scope. No switch of guide,
engine, beta or scene after results. Missing required transfer is an explicit
gap, not automatic evidence for the broad paper. This is not a SOTA leaderboard:
published objectives/policies supply scientific context, and their full pipeline
quality is not claimed without faithful dedicated reproductions.

## B6 — synthesis and publication decision

Always close with all tasks accounted for, including early stops. CPU analysis
and manuscript/gap report; up to 6 GPU hours only for frozen metric recovery or
diagnostic panels, never new fits or settings. Record every recovery's reason.

Required package: all-run/per-view results, nuisance/repeat and interaction
plots, held-out effects with uncertainty, gradient/allocation audit, exposure
matrix, source/data/environment locks, full resource accounting, reproducible
analysis, claim-evidence table, related-work distinction and manuscript or gap
report. Image panels use fixed hash-selected views and separately labeled
difficult cases. Human preference and geometry claims require new suitable
measurements; AI observations are not ratings.

Publication target is met only provisionally when there is a substantial NEW
explanation, a valid intervention, supported independent held-out consequences,
a useful condition/boundary, adequate stated transfer, and complete uncertainty/
negative reporting. A novel intervention without new knowledge is insufficient.
Conference acceptance is not guaranteed by this checklist or any p-value.

Terminal outcomes: SUPPORTED_EXPLANATION (manuscript candidate, not acceptance),
SCOPED_FINDING (valid but insufficient breadth for intended claim),
NO_NEW_EXPLANATION, INCONCLUSIVE_PRECISION, INFRASTRUCTURE_OR_DATA_GAP.
For the latter four, explicitly say the main-conference objective remains unmet.
Do not silently convert a failed mechanism study into a new method search.

## Resource caps and execution

| Phase | Final fits | Correctness probes, maximum | GPU-hour ceiling |
|---|---:|---:|---:|
| B0 review/design | 0 | 0 | 0 |
| B1 CPU feasibility | 0 | 0 | 0 |
| B2 route discovery | 48 | 8 | 52 |
| B3 condition mechanism | 40 | 4 | 44 |
| B4 confirmation | 132 | 8 | 138 |
| B5 transfer | 80 | 4 | 84 |
| B6 synthesis | 0 | 0 | 6 |
| Maximum if every gate opens | 300 | 24 | 324 |

The 324-hour maximum stays within the former 330-hour planning envelope; the
unused 6 hours are not an extra experiment allowance. These are ceilings, not
released work, expected costs, required spending or a power calculation.
One final fit has at most 1 GPU-hour including scoring. Preparation, prefixes,
teacher work, failed jobs and recovery consume the appropriate phase allowance.
If the fixed recipe cannot run, record a resource gap rather than changing image
resolution or settings after quality outcomes. Common 5M population abort is a
resource limit, not an algorithmic count cap. No quality-based reruns.

Use --account=ml_at_uva --partition=gpu --constraint=a6000 --gres=gpu:1,
verify actual NVIDIA RTX A6000, and enforce at most TWO project GPUs globally
across all work. One central array%2 or two serialized lanes; separate arrays
each%2 are invalid. CPU bulk analysis also uses ml_at_uva on a verified CPU
partition. Short metadata is allowed on login nodes; sustained work is not.

Before submission inspect root state, child specs, receipts, squeue and sacct -X.
Every row has phase/scene/seed/repeat/arm/context/objective/engine, source/input
hashes, Slurm ID and accounting status. The planning ledger contains null hashes
and no Slurm IDs until B1 freeze; it is never submission authority.

DAG: CPU prepare/spec lock -> GPU correctness -> CPU correctness release ->
fixed scientific array/metrics -> CPU audit -> written phase decision. No
prequeueing unopened scientific phases. Stop on failed scientific gates/caps.
One versioned infrastructure recovery per phase may retry an invalid task
within cap; retain the failure, and never reset old U1's used recovery history.
Pending dependencies are not failures. Leave unrelated jobs untouched.

All phases finish with DECISION.md, RESULTS.json, COST_AUDIT.json, task states,
running-job inventory and a session handoff. No subagents unless the user later
requests them. Separate future workers receive bounded scope and owned files.
The master owns root changes; immutable specs are superseded by new versions,
never edited to match outcomes. No messages, pushes or publication/submission
without authorization. Author identities remain pending.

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

> **Execution sequencing, 7 November 2026:** The user approved the explained
> recommendations and requested continuation with subagents as useful. The
> master sequencing and archived prior roots are in
> `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md`.
> Except for the explicit external-data amendment below, B1 requirements and
> caps remain in force; after B1 PASS prioritize real
> trainer correctness and runtime feasibility within B2's existing allowance.
> No scientific matrix or altered budget is released by this amendment.

> **Explicit external-data gate amendment, 7 November 2026:** Following the
> user-approved sequencing, B1 still fixes all six external scene identities
> and candidate split IDs and verifies basic availability, and keeps B4/B5
> recipes provisional. The detailed external-scene loader, mask, teacher,
> calibration exposure, camera/image and full byte audits move to a written CPU
> gate before B4 correctness or fitting. All must pass at that gate. Discovery
> may not select replacement scenes or alter those identities/splits from its
> outcomes. This exception does not defer any t02/t04 B2/B3 gate, claim freeze,
> phase cap, or the scientific B4 gate; a failure is a data gap. See
> `b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md` in the active base.

> **B1 work record, 7 November 2026:** The active base's
> `b1_master_20261107_v2/B1_PROGRESS_LEDGER.md` lists CPU checks, the preserved
> discovery-audit path failure and recovery, source/guide hashes, candidate
> map/route/resource controls, and open release gates. Six external scene/split
> identities are prospectively fixed, subject to the amended pre-B4 data gate.
> CPU checks do not establish real trainer or GPU parity. No scientific fit or
> GPU phase has been released by this record.

> **Stop decision, 7 November 2026:** Two B1 CPU infrastructure recoveries
> exceeded the one-recovery-per-phase rule in this plan. B1 is closed as
> INFRASTRUCTURE_OR_DATA_GAP; B2–B5 remain NOT_RELEASED and B6 early synthesis
> is recorded in `b1_master_20261107_v2/B6_GAP_REPORT_20261107.md` under the
> active base. Preserve both original failures, both recoveries and cancelled
> CPU audit 22632233. No new GPU work or scientific quality results occurred.
> `PROSPECTIVE_RECOVERY_AMENDMENT_DRAFT.md` is for user review only; it does
> not amend this plan, release a task or authorize further recovery.
