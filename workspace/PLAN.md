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

> **User-directed diagnostic exception, 7 November 2026:** The user's explicit
> instruction to submit a GPU test supersedes the prior stop for the bounded
> synthetic real-gsplat route diagnostic in `gpu_route_diagnostic_20261107_v1/`
> only. It has no FSGR trainer, VGGT teacher or quality endpoint and does not
> constitute B1 PASS or a scientific array release. Reserve at most 20 minutes
> on one A6000, accounting against B2's existing four-hour correctness allowance
> and the 324-hour overall cap. Preserve the earlier CPU-recovery deviation.
> The user has not explicitly changed scientific settings, seeds or numerical
> budget caps; reassess prospectively if measured cost exceeds the fixed limits.

> **GPU diagnostic result, 7 November 2026:** User-directed synthetic real-
> gsplat diagnostic 22632696 failed for missing ninja on PATH; versioned
> recovery 22632806 passed all five route choices on an actual RTX A6000.
> Combined Slurm allocation was 999 GPU-seconds (0.2775 GPU-hours) against the
> B2 correctness and overall limits. B2's one infrastructure recovery is used;
> retain both jobs. This verifies only synthetic rasterizer/route behavior, not
> actual FSGR/teacher/state/ADC callback or a held-out treatment effect. CUDA
> build dominated the elapsed time, which is not a fit-cost estimate. See the
> active base `gpu_route_diagnostic_20261107_v2/FINAL_RECEIPT_22632806.json`.
> B1 remains incomplete and no scientific phase is released by this result.

> **User override, 7 November 2026:** The user waives the B1 phase recovery
> limit and acknowledges the recorded deviation; preserve its record. The user
> removes the 1 GPU-hour per-fit gate. Other phase/overall accounting remains
> recorded; the authorized bounded real-trainer diagnostic and CPU replacement
> proceed regardless of the former per-fit limit. C01 is removed from the active
> matrix and shifted-map work is deferred. CS now uses visible rasterizer
> absgrad global L2 magnitude matching; map-on must center its priority
> multiplier to mean one. Freeze and audit revised source and matrices before
> discovery outcomes. Verify cached matched-target equivalence before changing
> the objective. The explicitly authorized t02 seed-42 restored trainer smoke
> is a correctness diagnostic, not a release of scientific fits. Same-state
> parity cannot be asserted across differing trajectories; post-ADC time
> requires a separate actual measurement or an explicitly labeled estimate.

> **User map reversal, 7 November 2026:** Restore historical aligned map-on
> growth threshold tau/(1 + 0.25 * mean priority); this supersedes the earlier
> mean-centering instruction. Preserve centered candidate and pending map-off
> diagnostic source unchanged. Use versioned `user_override_20261107_v1/
> controls_v2_historical_map/` as candidate, subject to integration and checks.
> Attention priority map construction is unchanged. Interpret the map-on effect
> as a joint spatial and threshold change; a spatial-only effect is not isolated.

> **Draft execution work, 7 November 2026:** User requested staging while the
> GPU diagnostic runs. `user_override_20261107_v1/discovery_draft_v1/` contains
> a structurally validated 96-row draft and blocked Slurm array; its worker is
> intentionally not a runnable scientific trainer. CS and map-on including
> native N/Z still need real integration and full release checks. CPU comparison
> job 22635197 found the existing cache differs from matched-live VGGT at t02
> step 1001 (MSE 0.57248634, cosine 0.96132493); no cached-target patch made.
> CPU 22635010 passed all 24 old configurations and 48 repeat checks, with
> receipt `MATRIX_RECEIPT_22635010.json`; this is not a new-CS/mapped audit.

## Current execution board — user-directed core wave, 7 November 2026

This board supersedes older phase-size/route descriptions where inconsistent;
original evidence remains historical. Main-conference understanding remains the
objective. Core wave is prospectively defined as 32 fits, one execution repeat:
24 map-off = t02/t04 x seeds42/43 x N/Z/C00/C10/C11/CS, and eight aligned-map
= t02/t04 x seed42 x C00/C10/C11/CS. A separate supplemental 64-row draft covers
the other rows from the prior 96. C01 is removed; shifted map is deferred.
Core has no duplicate execution repeats and aligned map only one seed, so it
cannot by itself estimate execution-repeat variance or replicate the map
interaction across seeds. Existing pooled confirmation/causal claims cannot be
silently treated as validated by this reduced matrix; freeze a revised inference
and follow-up policy before outcomes.

| Workstream | State and scope |
|---|---|
| Research question | COMPLETE as framing; publishable novelty and result unproven. |
| Data/control preparation | INITIAL PREPARATION COMPLETE: discovery input metadata, candidate controls and older config CPU audit; new CS/map integration, exact exposure and scientific release remain open. |
| First GPU check | COMPLETE: synthetic actual-gsplat 22632806 with proxy feature. |
| Real FSGR trainer checks | IN PROGRESS: all six map-off arms completed 1001–1100 with callback activity; parameter hashes differ at step1001 and numerical parity not resolved. Aligned-map one-step check 22641925 queued. |
| Core discovery | DRAFT NOT RELEASED: `user_override_20261107_v1/discovery_core32_v1/`; no scientific jobs queued. |
| Checkpoint and metrics | IN PROGRESS: native checkpoint currently serializes teacher; versioned teacher-exclusion candidate and synthetic CPU verification exist, real resume/renderer/scorer validation outstanding. |

C11 early-step mean wall time ~2.0185 s over steps1010–1100 on one A6000 with
instrumentation: this is not an exact 30k runtime or a post-ADC benchmark.
User requested hardware limits inquiry; partition gpu QOS reports MaxTRESPerUser
32 GPUs, subject to scheduling and other limits. This inquiry does not lift the
current project-wide maximum of two concurrent GPUs. Neither a smoke completion
nor availability of GPUs releases the scientific phase; all named correctness,
data, scoring and exposure gates must pass prospectively.

## User override — 44-fit core and 16 project GPUs, 7 November 2026

The user overrides the former global two-GPU limit: maximum 16 concurrent
project GPUs across all arrays, probes, fits and scoring. A central %16 array
is acceptable; independently throttled arrays must never exceed 16 combined.
User permits ml_at_uva, spinquest_standard and torrey-group, with ml_at_uva
preferred and other accounts used only when verified and materially faster.
This supersedes earlier account/concurrency statements. All existing research,
data and integrity gates still apply.

The core changes from 32 to 44: 24 map-off t02/t04 x seed42/43 x six arms; 16
aligned t02/t04 x seed42/43 x C00/C10/C11/CS; four additional map-off repeats
for t02/t04 seed42 N/C00. The earlier 32 draft remains history. A separate 52
row supplemental draft preserves the rest of the former 96. Core execution
repeats cover native and sham only, not all feature arms; no universal noise
bound follows. Confirmatory analyses and priorities must be frozen before fit
outcomes. The staged structure is `user_override_20261107_v1/discovery_core44_v1/`.

Real C10 aligned-map one-step probe 22641925 and synthetic teacher-exclusion
serializer tests 22642006 COMPLETED 0:0; map test confirms live sampled priority
and accumulation, not a growth event or full runner. Real step1001 parity
comparison `tensor_parity_v1` is running/queued; threshold <1e-4 for every
requested tensor pair and statistic per user, with failures preserved. The
serializer is not yet integrated into actual trainer, no real save/reload or
verified 100–200MiB checkpoint. The evaluator remains blocked/not integrated;
post-training DreamSim and full scientific release need exact validated worker,
source/data/teacher/restore/exposure/accounting/metric checks. User authorizes
44-fit submission once numerical parity and integrated one-step save/reload +
evaluation pass, subject to these scientific validity gates. No fit submitted.

> **Step-1001 numeric parity pass, 7 November 2026:** User-directed real A6000
> tensor comparison 22642505/22642531 passed all 40 gradient/update checks at
> max absolute difference <1e-4 for Z/C00 and pairwise C10/C11/CS, including
> means, scales, quats, opacities and features_dc. Largest observed difference
> was 7.12e-6 (Z/C00 means gradient). See `tensor_parity_v1/RECEIPT.json`.
> This is scoped to this restored step, seed, scene and independent executions;
> it does not establish all-step/scene parity, later effects or final release.

> **Real checkpoint diagnostic, 7 November 2026:** User-directed A6000 job
> 22642712 wrote a teacher-excluded step1001 checkpoint, 67,589,854 bytes,
> excluded 1,797 teacher tensors and reloaded Gaussian parameters exactly in
> the same process. It FAILED during subsequent validation rendering because a
> training-only diagnostic hook required cam_idx absent on evaluation cameras.
> Preserve the failure and output; versioned correction 22643225 submitted.
> This is not a step29999 size, fresh-process/full-state restore, complete metric
> pipeline pass, or scientific phase release. A full 44-fit runner remains
> blocked pending implementation, pre-outcome lock, validation and scoring.

> **User auto-launch instruction, 7 November 2026:** User explicitly authorizes
> the 44-fit wave at global <=16 GPUs immediately after actual merged-worker
> one-step fresh-process rendering/scoring passes, with parity already passed.
> This explicit wave authorization supersedes prior numerical per-fit, phase
> and overall caps insofar as they would prevent this 44-fit wave; continue
> to record all allocated GPU time and preserve actual failures. The final
> endpoint checkpoint is needed for rendering/evaluation, not optimizer/RNG
> resumption; verify fresh-process Gaussian render, and do not require final
> training-state resume. Restore of shared step1000 still requires full state.
> A checkpoint and durable training receipt must precede independent scoring,
> including when the latter fails. `merged_candidate_v2` is the current worker
> under one-step test 22644348; no scientific array has yet been submitted.

> **User-directed core44 launch, 7 November 2026:** Real merged-worker aligned
> one-step smoke 22644348 COMPLETED 0:0. Its training stage restored the common
> prefix, completed step1001, wrote a teacher-excluded 67,589,854-byte checkpoint
> and durable training receipt before a fresh evaluation process rendered all
> five t02 validation views and wrote per-view/mean/tail DreamSim open_clip_vitb32,
> PSNR/SSIM/LPIPS/count JSON. It is a one-step diagnostic, not a quality result.
> Prelaunch input freeze 22644306 and current teacher-weight hash 22644419
> completed, parity 22642531 passed, and independent release check 22644515
> bound source, inputs, receipt and validation coverage. Under the user's explicit
> auto-launch direction, `merged_candidate_v2/full.slurm` array 22644544 was
> submitted on ml_at_uva as 0-43%16, with outputs on scratch. Check actual Slurm
> accounting; preserve every failure, negative, seed and resource abort. Jobs
> save checkpoint/receipt before a fresh separate validation/scoring process.
> The two component objective and map threshold shift remain disclosed; no
> conference-ready causal finding or successful completion is implied.

> **Hardware option, 7 November 2026:** The user permits A100 GPUs in addition
> to A6000 and prefers avoiding V100. Current core44 array 22644544 remains frozen
> A6000-only, with six active, two completed and the rest pending at this note.
> The current worker explicitly rejects non-RTX-A6000. Do not silently mix GPU
> types within already frozen paired comparisons: A100 use requires a separately
> versioned, prospective hardware parity/restore/route/metric correctness check,
> per-row GPU records and an assignment scheme that preserves experimental
> comparability. User permission does not itself establish numerical equivalence.

> **B4 data/prefix preparation, 7 November 2026:** While core44 runs, user
> requested CPU audit and staging only. `b4_scene_prefix_preparation_20261107_v2/`
> contains six-scene loader/dimension audit 22650620 and independent intrinsic
> convention audit 22650756, both COMPLETED 0:0. A fixed-ID parser uses
> target-assisted supplied SfM, existing corrected train/truck cameras and
> images_4 for Mip-NeRF360 with zero-origin proportional calibration to actual
> image dimensions. The original v1 audit 22650495 exposed one-pixel mismatch
> in Mip360 pre-downsampled cameras and is preserved. Upstream resize/crop and
> pixel-origin provenance remain unknown; these checks do not prove geometric
> correctness. No quality outcomes or B4 GPU job were produced. Twelve prefix
> scripts are staged, fail closed and await discovery/B4 phase gates and actual
> independent prefix restore/teacher/exposure validation. Actual CPU batch
> probe first attempt 22650856 failed because CPU-only Torch could not pin
> accelerator memory, preserved; CPU-only identity-pin recovery 22650955 is
> running. Global project GPU cap stays 16 across discovery and all other work.

> **User-authorized B4 prefixes, 7 November 2026:** User authorizes 12 native
> step0..1000 prefixes for fixed six scenes and seeds42/43, not B4 outcome fits.
> CPU datamanager batch array 22650955 and collector 22651001 completed 0:0; all
> six pass image/camera/split batch checks with CPU-only pin_memory bypass.
> Operational camera/resize provenance limits and all-view SfM exposure remain.
> Prefix array throttle must be %2. To maintain the global 16-GPU cap, discovery
> array 22644544 was reduced from %16 to %14. `b4_native_prefix_execution_20261107_v1/`
> is the locked candidate: verifies scene/input hashes, supplied SfM point count,
> actual step1000 grad2d/count zero after callback, checkpoint/sidecar/complete
> state and first-forward digest. No B4 causal fits, teacher exposures or
> confirmation decision are authorized solely by this prefix instruction.

> **B4 prefix array submitted, 7 November 2026:** User-authorized native prefix
> array 22651369 was submitted under ml_at_uva with throttle %2; discovery array
> 22644544 is now %14 to keep the combined maximum at 16 GPUs. Prefix worker
> checks exactly zero grad2d/count at step1000 before writing prefix metadata;
> all 12 rows and failures will be accounted by dependent CPU collector 22651488.
> The six actual CPU training/validation batch checks passed 22650955, with a
> CPU-only pin-memory substitution. Prefix success and independent restoration
> are still unverified; B4 causal outcome fits remain gated.

> **Parallel preparation, 7 November 2026:** While core44 and user-authorized
> prefixes run, a fixed, outcome-blind discovery audit/contrast script and
> analysis record were staged at `discovery_completion_audit_20261107_v1/`.
> CPU collector 22652190 is queued afterany:22644544; it preserves every task,
> failure, validation view, metric, count and prespecified contrast and cannot
> release B4. Confirmation B4 claim direction remains to be frozen after
> discovery and before fresh-scene outcomes. A separate CPU-only candidate
> context job 22652273 constructs train-only four-view memberships for the six
> fixed external scenes using discovery's pose-spread anchor rule; it does not
> run the teacher or authorize any B4 outcome fit. Upstream all-view SfM remains
> target-assisted. Check all terminal accounting and receipts before use.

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
