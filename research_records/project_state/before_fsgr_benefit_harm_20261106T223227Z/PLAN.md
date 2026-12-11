# Paper 2: understanding guidance and Gaussian allocation

> **User stop, 6 November 2026:** Work stopped by request. U1 remains incomplete; U2–U6 are not released, with no scientific fit or GPU correctness probe submitted. At the last queue check only unrelated interactive job `22555148` was running and was left untouched. See `local_artifacts/session_handoffs/U1-audit.md` and `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/continuation_20261106/STATUS.md` before any resumed work.

> **Latest discovery preparation:** CPU jobs `22559162` and `22560181` completed draft discovery locks and validation-image hashes. The U2 candidate remains hard-stopped, and the latest correctness/lineage work uses CPU-only synthetic tests; no GPU probes or scientific fits have run. U1 is IN_PROGRESS; prior historical gap and design snapshots remain preserved.

> **Current U1 state:** Resumed CPU audit and implementation preparation are in progress. All six planned scenes are acquired with provisional split/loader and camera-scaling receipts. U2 and U3 control/worker candidates have CPU tests but are not frozen or released. No scientific fits or GPU probes have run; the one U1 infrastructure recovery was used for a failed mask-audit prototype. Current evidence and remaining gates: `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/continuation_20261106/STATUS.md`. Recheck live Slurm before submission.

> **Latest U1 update:** CPU acquisition `22555162`, inventory `22555169`, split assessment `22555193`, loader metadata audit `22555260`, and dimension audit `22555279` completed successfully as jobs; the latter identified uncorrected camera/image dimension mismatch for train and truck. Candidate splits remain provisional. CPU mask-loader check `22555280` was running at last observation. U2–U5 remain NOT_RELEASED; no scientific or GPU jobs submitted. See U1 worker receipts for current state.

> **U1 resumed, 6 November 2026:** Following restored scheduler access and the user’s instruction to proceed, data acquisition and remaining audits are underway. CPU acquisition job `22555162` is running under `ml_at_uva`; no scientific fits or GPU probes have been submitted. Previous U1/U6 gap records remain historical. U2–U5 remain NOT_RELEASED pending U1 requirements and written decisions.

> **Scheduler retry:** CPU test job 22554298 completed successfully on `standard-rivanna` under `ml_at_uva`. Scheduler access is restored; U1 data, source and novelty gaps remain, and U2 is not released. See `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/scheduler_recheck_20261106/RECEIPT.md`.

> **Execution update, 6 November 2026:** U1 ended in `INFRASTRUCTURE_OR_DATA_GAP`; U2–U5 were not released. Scheduler queries were denied and prospective confirmation data were not verified. U6 CPU-only gap synthesis is complete at `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u6/20261106_u1_gap_v1/`. No job was submitted in this attempt; live scheduler inventory is unknown. See `local_artifacts/session_handoffs/U1-audit.md` for remaining prerequisites. The initial design and historical board below are preserved as written, not current release status.

Master design v1, 6 November 2026. Read AGENTS.md and GOALS.md first.
This is an explanation study, not another search for a winning FSGR variant.
The user requested this plan; no scientific job is submitted by writing it.
U0 is complete. U1 is next. Child implementation, data and correctness receipts
are required before any GPU release. A later instruction to execute/proceed can
advance the bounded phases sequentially without repeated routine permission.

## Question, contribution and scope

When does guidance supply useful scene information, and when does it change an
adaptive allocation trajectory without a demonstrated information advantage?
Separate continuous feature optimization, discrete selection/history, population
growth and repeat sensitivity, then measure consequences on held-out views.

Enough is a novel, controlled and independently replicated explanation, including
its limits and a practical consequence. A winning method, a complete theory of
3DGS, geometry improvements and a predictor of every failure are not required.
CoR-GS already links randomness/disagreement/error; generic variability alone is
insufficient. Read papers/paper2/UNDERSTANDING_LITERATURE_REVIEW_20261106.md in
github/jhapl-nerf/. U1 must map the proposed new claims against closest prior work.

The closed R0–R5/JRTG cycle remains NO_GO. Its complete former root plan/goals
are archived at local_artifacts/project_state/
20261106_before_understanding_plan_v1/. Its artifacts stay immutable at
local_artifacts/fsgr_research/20261105_reliable_allocation_v1/.
Unused old budgets do not transfer. Structure preservation, sparse-view methods,
new remedies, attention extractors and parameter sweeps remain outside this plan.

## Claim ladder: questions, tests and permissible conclusions

| ID | Question / falsifier | Required evidence | Limit |
|---|---|---|---|
| C1 | Is a guidance gain spatially informative? An aligned advantage disappearing against matched nulls contradicts that explanation in this regime | Aligned versus fixed shifted maps; repeat/control paths; histogram and amplitude checks; independent confirmation, with matched-population controls | A null result for one cue/weight is not proof that all guidance is useless |
| C2 | Do continuous feature updates and feature-driven density statistics have distinguishable consequences? | F versus routed R; identical continuous gradients and optimizer updates before ADC intervention; fixed-history feature on/off contrasts | A changed callback or extra backward pass alone is not the feature mechanism |
| C3 | Can allocation history/parent choice change held-out outcomes beyond count alone? | Joint-history replay crossed with feature on/off; separate within-state equal-count parent interventions; held-out endpoints | Replay jointly controls masks/counts/order/RNG; do not call its RMS reduction a variance-explained fraction or isolate identities from replay alone |
| C4 | Does the explanation generalize and clarify failure risk? | Independent scenes, strong initialization, another density-control implementation; per-view tails and repeated-run outcomes, including exceptions | Stability is not accuracy; training residual is not generalization; low disagreement can accompany shared bias |

C1/C3 are the central allocation question. C2 and the full-history/feature cross
remain scoped local findings: U4/U5 do not repeat those feature contrasts.
Before U4, choose ONE primary allocation contrast: A−T, QA−QT, or the interaction
(A−T)−(QA−QT). Freeze a directional or equivalence claim and its exact estimand;
do not test every headline and report only the favorable one. Confirmation of
population-controlled alignment effects is not confirmation of every replay route.

## What to look for, without deciding the answer in advance

| Observed pattern, with valid controls | Permissible interpretation / next check |
|---|---|
| F differs from Z, but S reproduces the difference | Execution-path nuisance may explain the apparent feature effect; inspect F−S before crediting feature gradients |
| F and R differ after verified same-state gradient parity | Feature contributions to density statistics can matter; use fixed-history feature contrasts to separate continuous effects |
| Feature on/off differs even under one prescribed history | A conditional continuous-optimization effect exists; history-by-feature interactions may change it |
| A beats T, and QA beats QT at equal event populations | Alignment contains useful allocation information in this regime, beyond a count-only explanation; check transfer and cost |
| A−T changes or vanishes under QA/QT | The conclusion depends on growth amount or the quota-policy intervention; not proof of pure count mediation, since the policy also changed |
| A and T are precisely equivalent despite displaced maps and changed selections | Spatial alignment is unnecessary to this accuracy margin for this cue/recipe; this does not reject all learned guidance |
| Equal-count event branches have different held-out responses | Parent identity can matter locally beyond number; global propagation still requires end-to-end evidence |
| Replay reduces repeat disagreement but not held-out error | Reproducibility and accuracy separate under this joint intervention; test novelty beyond known disagreement/error observations |
| Means improve while tails or another metric regress | Report a qualified trade-off; average benefit is not a universal failure-risk reduction |
| A discovery explanation fails on strong initialization or another implementation | Generality is refuted/narrowed; do not rescue it with a new weight, seed or favorable subset |

These are conditional interpretations, not assertions that the corresponding
results already exist. A hypothesis failing can be informative, but a wide
interval, ineffective manipulation or invalid control remains unresolved.

## Common protocol and endpoints

- Discovery: existing t02/t04 validation only. Two captures are one campus,
  not independent sites. Use seeds42/43, two execution repeats per seed where
  specified. Repeats measure within-initial-state sensitivity, not new scenes.
- Reference implementation: actual Nerfstudio Splatfacto plus separately named
  FSGR controls; do not rename disabled FSGR as native. Common native step1000
  states are reused only after complete-state compatibility verification.
  New interventions start at1001; these are late-onset causal probes, not a
  claim that historical full FSGR was trained identically from initialization.
- One fixed existing VGGT global-attention-times-error guidance family; no
  teacher/backbone search. U1 pins extraction layer/head aggregation, context,
  resizing, normalization, pixel-to-Gaussian mapping and source hashes. Teacher
  context contains fitting RGB only. Dropout and saliency-weighted L1 are off in
  all primary arms, avoiding an additional objective route. FA is not historical
  full three-component FSGR. Default feature beta=1e-5, map strength=0.25; U1 must
  verify these refer to the existing normalized objectives. Any incompatible
  definition is resolved/documented before quality runs, not tuned to outcomes.
- T is a deterministic half-width/half-height toroidal shift of the final
  training-image attention map before error weighting. Preserve attention values,
  histogram and strength; keep error maps unchanged. Verify the operation after
  all crop/resize transforms. Report wrap boundaries and overlap: this tests
  alignment, not every possible notion of semantics. Uniform-random parent
  selection in U3 supplies a different null; do not mistake dropout for a map null.
  Record nonconstant map content, displaced high-weight regions and actual
  selection differences. A flat cue or ineffective manipulation cannot establish
  absence of useful spatial information from a functioning guide.
- Freeze one geometry-based master split and exact view IDs per scene; renderer
  fitting and teacher context exclude held-out RGB. No per-test-view latent,
  camera, exposure or appearance optimization. Record calibration RGB exposure
  separately. Preserve historical target-assisted calibration disclosures;
  confirmation uses fitting-only calibration/initialization where available, or
  clearly marks official all-image camera estimation as target-assisted. Never
  conflate dense train-includes-target recreation with novel-view generalization.
- New confirmation uses strong standard SfM initialization, same fixed image
  resolution and camera recipe for paired intervention arms. Freeze train/test
  masks, background, camera optimizer policy, feature preprocessing and metrics.
  Native-fit camera optimization, if enabled, never uses evaluation RGB and is
  identical across paired arms. Do not alter settings to rescue an arm.
- Scientific fits: common final step29999 (30k convention), with predeclared
  intermediate checkpoints5000/15000; no best-checkpoint selection. Start/finish
  semantics and densification stop are pinned in child specs.
- Primary confirmatory quality endpoint: per-run mean held-out DreamSim, lower
  better. Primary contrast is selected once after discovery and before fresh
  confirmation. Always retain PSNR, SSIM, LPIPS and all per-view results.
- Risk endpoints: worst20% view DreamSim (ceil(0.2N), at least1); signed per-view
  changes; within-seed repeat differences where repeats exist; resource/nonfinite
  failures. A view tail is not a run-failure probability. Do not invent a universal
  bad-DreamSim cutoff or estimate rare catastrophic-event rates from three seeds.
- Practical interpretation margins: 0.005 absolute mean DreamSim, 0.010 absolute
  tail DreamSim. These are prospective engineering margins, not established human
  JNDs or conference requirements. A near-equality claim requires a paired 95% CI
  entirely within the relevant margin; a nonsignificant test is not equivalence.
- Report effects per view/seed/scene, then equal-weight scene means. Repeat-average
  before scene aggregation. Use paired scene-level intervals, all-scene plots,
  leave-one-scene and leave-one-dataset checks; views/repeats are not independent
  scene samples. Six scenes give limited uncertainty resolution. Freeze bootstrap
  and sensitivity calculations before U4, disclose assumptions and do not make
  extra primary claims through uncorrected multiple testing.
- Logs: pre/post-event counts, candidate/selected parent IDs, clone/split/prune
  masks, child ancestry, sampling streams, gradient provenance, camera queue,
  feature gradients, losses, GPU type/time, teacher preparation, peak memory and
  total rendered work. Trace count changes must respect callback order.
- Counts alone are not effective representation capacity or equal rendering
  cost. Record population trajectories, visible contributions and timing. All
  counterfactual controls must state exactly which variables they fix.

## U1 — feasibility, novelty and frozen child specifications

CPU/read-only phase; no new scientific fits. Do these in order:

1. Archive current roots; pin AUTH-94, R1/R2/R3 receipts and literature evidence.
   Reuse valid existing analyses; no duplicate fits just to regenerate a figure.
2. Inspect official CoR-GS and Perceptual-GS papers/code and a second density
   implementation, plus relevant AbsGS/RevDGS controls. Produce NOVELTY_MATRIX.md
   with exact differences, code versions and unresolved overlap. If the proposed
   experiment merely repeats an existing explanation, revise the question before
   runs or record NO_NEW_EXPLANATION. Do not silently switch to a method paper.
3. Audit current feature/zero-gradient, map, quota and replay source routes.
   Freeze what each arm changes. Rule out data/model wrapper mismatches first;
   numerical execution differences are measured nuisance effects, not assumed zero.
4. Inventory prospective scenes without inspecting rendered test outcomes:
   Mip-NeRF360 bicycle/garden/room; Tanks&Temples train/truck; DeepBlending playroom.
   Record availability, initialization, exact masks and separate RGB exposures.
   Data-only substitutions must be frozen before outcomes; do not substitute
   a scientifically unfavorable or resource-failing scene.
5. Write U2/U3 child specs, 8-arm manifest, RNG/lineage and image-shift checks,
   planned contrasts, practical margins and Slurm DAG. Design extra-backward
   computation parity for F/R and S controls; protect optimizer/statistics state.
   Implement a true exogenous typed-count schedule for U4 QA/QT if feasible.
   A current-state native quota does NOT meet this requirement.

Done: source/input hashes, novelty matrix, DATA_MANIFEST.json, CLAIMS.md,
U2_SPEC.json/U3_SPEC.json, row-level planned tasks, unit checks and U1_DECISION.md.
Entry to U2 requires a valid, nonredundant testable question and implementable
controls. A failed audit goes to U6; missing essential data/code is an explicit
gap. No child can be declared valid by its image quality.

## U2 — component routes and information controls on discovery data

Eight fixed arms, t02/t04 × seeds42/43 × two execution repeats =64 final fits:

| Arm | Continuous fitting loss | Density-control route | Purpose |
|---|---|---|---|
| N | Native photometry | Actual native | Real baseline |
| Z | Same photometry, FSGR wrapper | Guidance disabled | Wrapper control |
| S | Z plus live feature-graph execution, zero applied feature gradient | Same as Z | Execution-path control; not a feature method |
| F | Photometry plus feature loss | Combined-loss gradients | Feature-only route |
| R | Exactly the same continuous loss/gradients as F | Photometry-only ADC statistics | Separate feature-to-density from feature-to-parameter route |
| A | Photometry | Aligned attention-times-error growth | Map-only guidance |
| T | Photometry | Shifted attention-times-error growth | Alignment null |
| FA | Photometry plus feature loss | Aligned map with combined-loss gradients | Interaction; not the historical full FSGR |

F and R must perform the same extra gradient work; substitute only the ADC
statistic. S computes the same teacher path without changing applied gradients.
Verify branch gradient identities, loss scales and camera sequences. Any masking,
normalization or graph-induced rasterizer behavior belongs in the source audit.
Parity is checked at the SAME restored state: F/R continuous gradients and total
loss agree there, while feature-on total loss intentionally differs from native.
All branches share initial RGB/native photometry. After an intended intervention
changes the field, subsequent F/R gradients need not remain equal.

First: up to8 short correctness probes, at most4 GPU-hours including shared
preparation. Verify complete restoration, first RGB/loss, feature nonzero/frozen
teacher gradients, zero-gradient S, F/R continuous-gradient parity, ADC statistic
separation and exact shift placement. Gradient/identity tests are meaningful here.
Then release all64 final fits together behind the correctness receipt; no
quality-based early stopping. Final fits have1 GPU-hour each including scoring.
U2 total ceiling68 GPU-hours. No beta/lambda sweep or quality-based repair.

Readouts: N−Z and Z−S nuisance effects; F−S (and F−Z), R−F route contrast; A−T
alignment; FA−A−F+Z interaction, all with repeats and all metrics. Main native
comparisons remain visible even when the mechanism uses Z controls.

Done: all64 statuses, correctness/source/exposure audits, effect table and panels,
joint-control limitations and U2_DECISION.md. If controls are invalid or all
candidate contrasts are unresolved with no distinguishable mechanism/equivalence
bound, stop at U6. Useful harm, bounded near-equality, or informative interactions
can advance; A/FA beating N is not an entry requirement. Freeze a specific
candidate explanation and falsifier before U3, without changing U3 arms.

## U3 — controlled allocation interventions with held-out outcomes

U3a: full-history cross,32 final fits =4 capture/seed cases ×2 donor histories
×feature off/on ×two execution repeats. Donors are the prespecified U2 repeat0
Z and A, never the best-scoring run. Replay in one common wrapper/optimizer;
history identities/counts/order/split RNG are prescribed. Teacher maps are not
reapplied during replay. Feature on/off retains the same history while changing
continuous updates. Evaluate final held-out images as well as training/RGB repeat
disagreement. Replay is an oracle diagnostic; no deployable-method claim.

U3b:40 short within-state forks =4 cases ×two native event states ×five arms.
Use states immediately before the first refinement at/after steps3000 and10000
from U2 N repeat0. If the frozen schedule has no such event, U1 pins the next
actual events before U2 starts. Arms: gradient-ranked event control, its execution
repeat, aligned-ranked, shifted-ranked and uniform-random parent choice.
Every branch uses identical typed growth/prune counts, operation order, standardized
split random draws, common initial field/cameras and photometric updates. Freeze
further topology changes for exactly500 optimizer steps and evaluate held-out
images before and after. These are local event effects, not full-run methods.

The child spec must define a sufficiently large, common eligible parent universe,
tie-breaks, disjoint clone/split masks and lineage/child-slot pruning correspondence.
Do not copy stale masks between unrelated evolved fields. If a branch cannot
honor quotas legally, mark the matched intervention invalid; no padding, cap
adjustment or hidden fallback. Candidate pools must permit genuine identity
differences; selecting all candidates is not a parent-selection test.

Check candidate/selected overlap, event RGB discontinuity, growth location/scale,
gradient changes and held-out mean/tail. Fixing counts within each forked event
separates parent choice from amount locally; it does not equalize global histories.
Do not regress a causal percentage from observational ancestry/quality correlations.

Ceilings:32 final fits at1h,40 short forks at6min, up to4 correctness probes/shared
preparation within2h:38 GPU-hours total. One versioned infrastructure recovery
per phase allowed within existing task slots/budget; never replace a valid result.

Gate after completing all declared tasks: a candidate explanation must survive
its falsifier, nuisance controls and valid identity/history intervention, and
connect to held-out error or a bounded absence of an anticipated effect.
Training-loss RMS alone or stable-but-wrong outputs cannot pass. If evidence is
contradictory, redundant with prior work, or intervals cannot distinguish the
candidate explanations, record INCONCLUSIVE/NO_NEW_EXPLANATION and go to U6.
Do not invent a replacement remedy. A scoped negative finding can pass if it
adds new knowledge and has a genuinely testable independent confirmation.

## U4 — locked independent-scene confirmation

Entry: U1–U3 receipts valid, one novel primary claim and signed contrast frozen,
analysis code/thresholds fixed before any confirmation outcomes are inspected.
Freeze expected directions/equivalence alternatives and what would falsify the
claim. Discovery may choose the claim; confirmation may not choose a new one.

Six scenes listed in U1 ×seeds42/43/44 ×eight arms =144 final fits:
N, Z, A, T, QA, QT, official Perceptual-GS, official CoR-GS. All are retained,
even when a published method loses. QA/QT use the same exogenous typed
birth/removal count schedule recorded from the corresponding N donor, with
aligned/shifted ranking respectively. Schedule source is pinned before guided
outputs exist; roles are diagnostic, not actual native. Exact per-event populations
must match QA/QT, not merely final sizes or nominal caps. Their common candidate
universe/operations are frozen; differences from natural A/T selection are disclosed.
Count control still does not equalize primitive footprints or rendering cost.

Eight short feasibility/correctness probes and shared preparation have6h total;
each final fit has1h including final metric scoring. Total ceiling150 GPU-hours.
Recipes, resolution, published method tuning and backend selection are frozen
before quality runs. Use published defaults adapted only for documented common
data/camera/evaluation requirements; report deviations and teacher/init costs.
Do not call a heavily modified implementation an official reproduced method.
Published pipelines may have different initialization or schedules; disclose
those exposures and treat their scores as pipeline context, not an isolated
causal effect of guidance. Paired N/Z/A/T/QA/QT share the pinned initialization.

N donor jobs precede QA/QT only for the tape/count manifest; no outcome-based
selection. If the count controller or a required published comparator is not
valid/feasible within cap, record the missing comparison and stop the associated
claim. A missing comparator is a gap, not a scientific defeat or permission to
replace it with an easier one. No unpublished result may tune the locked recipe.

Evidence standard: report the paired primary effect and95% scene-level interval,
with per-scene/seed results. A directional quality claim needs its interval to
exclude zero in the declared direction and an effect reaching the prospective
practical margin; a near-equality claim needs the interval inside that margin.
For a broadly shared effect, at least4/6 scene means and2/3 dataset means must
support its declared direction; otherwise restrict the claim to a predeclared
stratum with adequate evidence or mark it unresolved. Do not select a new subgroup
after viewing failures and call it confirmed. Secondary tails/metrics expose
trade-offs; they do not override a failed primary claim. Report robustness to
leaving out scenes/datasets; six scenes are a bounded screen, not proof of universality.

Advance on supported NEW explanation, including a supported negative/equivalence
claim, not on beating all baselines. An unsupported or imprecise primary claim
goes to U6. No seed expansion or extra scenes to cross a significance threshold.

## U5 — transfer beyond the discovery implementation

Entry: U4 supports the declared explanation and a second implementation was
source/semantics-audited in U1. Use an existing gsplat-based standalone 3DGS
implementation with a distinct density-control path, not merely a new wrapper
around the same FSGR strategy. Pin which code is actually independent. If shared
rasterization remains, explicitly limit backend-independence claims.

Mip-NeRF360 bicycle and Tanks&Temples train ×seeds42/43/44 ×five arms ×two repeats
=60 final fits. Arms: actual second-implementation native, aligned, shifted,
quota aligned and quota shifted. This preserves every eligible U4 primary contrast.
Donors are native repeat0. Equal typed
event schedules are exogenous and audited as in U4; diagnostic quota arms are
not native or new deployable methods. Canonical preprocessing and teacher signal
are fixed before these outputs exist. Use strong initialization.

Four short correctness/preparation probes have4h total; final fits1h each:
64 GPU-hours total. Include gradient/count semantics and repeated native controls.
Test the exact allocation explanation, not equality of raw scores between engines.
Feature-routing findings cannot be generalized through this map-only transfer.

Done: all60 rows and same signed contrasts/controls. A broad implementation claim
requires the predeclared allocation contrast to meet its directional/equivalence
criterion on the combined two-scene analysis without a practically opposite
effect in either scene. With only two transfer scenes, report narrow scope and
wide uncertainty. Failure narrows/refutes generality; do not change the engine
or criterion. A narrow result is preserved but does not automatically meet this
plan's broad-paper target. Finish at U6.

## U6 — synthesis, enough-evidence checklist and terminal decision

Always run after the last eligible scientific phase, including early no-go.
Ceiling10 GPU-hours for required metric recovery/teacher preparation/rendered
diagnostic panels, with no new fitting or settings. Use CPU Slurm for bulk
analysis. Do not spend an allowance just because it remains. Any recovery is
versioned and can only reproduce the frozen endpoint, not select a new outcome.

Required package: all-run/per-view tables, losses/topology/cost traces, fork and
quota audits, figures, exact environment/source/data receipts, protocol, exposure
matrix, frozen specs, claim/evidence table and a manuscript draft or explicit gap
report. Keep the data package downloadable with relative links. Save terminal
decision and running-job inventory. Authors pending; no external submission.

Enough for the intended understanding-paper candidate means ALL of:

1. At least one nonredundant explanatory claim survives the closest-paper/code
   comparison. The claim is more specific than variability or attention helps.
2. A valid causal intervention distinguishes the proposed mechanism from wrapper,
   execution, count and random-placement alternatives relevant to that claim;
   attribution remains conditional on the controlled setting, not a universal
   decomposition or percentage of variance explained.
3. The explanation has a confirmed held-out consequence, or a precisely bounded
   absence of a proposed consequence, on independent scenes. Training fit and
   attractive panels alone are insufficient. All metric conflicts are retained.
4. Strong initialization and the second implementation support the stated scope;
   negative transfer is reported and broad claims are withdrawn when necessary.
5. There is a practical lesson: a validated diagnostic, a controlled boundary or
   an evaluation/control principle justified by results. No new method win required.
6. Uncertainty, exceptions, all negatives/resource failures, costs and reproducibility
   are accounted for. Conclusions are no stronger than the available precision.

Visual review: fixed hash-selected held-out views and separately labeled difficult
cases; full-frame plus equal-scale crops, GT, anonymous predictions, differences
and map overlays. No favorable-crop selection for the main evidence. AI comments
are labeled. Human review is useful context; human-preference or geometry claims
are excluded unless a separate adequate study/measurement actually exists. Lack
of human ratings does not invalidate a controlled image-metric mechanism claim.

Terminal states: SUPPORTED_EXPLANATION (ready for manuscript/novelty review, not
guaranteed acceptance); SCOPED_FINDING (valid but narrower than the broad-paper
target); NO_NEW_EXPLANATION; INCONCLUSIVE_PRECISION; INFRASTRUCTURE_OR_DATA_GAP.
All are completed research outcomes when tasks/limits are accounted for. Stop;
new remedies, scenes, seeds, predictors and parked alternatives need a new design.

## Slurm execution and campaign management

Active design base: local_artifacts/fsgr_research/
20261106_understanding_allocation_v1/. Create u1/…u6/, separate immutable campaign
source/config/input snapshots and append-only execution receipts. Root PLAN is
the working board; frozen child specs and PLAN_DESIGN_v1.md are not retroactively
edited. Source fixes get a versioned recovery and a stated correctness reason.

Before submission inspect PLAN, child manifests, receipts, squeue and sacct -X.
Every task has a stable phase/scene/seed/repeat/arm ID and input/source hash; a
collector reconciles manifests with scheduler accounting. Pending dependencies
are not failed tasks. Never cancel unrelated interactive or other-session jobs.

GPU requests: --account=ml_at_uva --partition=gpu --constraint=a6000 --gres=gpu:1.
Verify actual NVIDIA RTX A6000 inside each job; fail clearly on a mismatch.
At most TWO project GPUs concurrently across all arrays, probes, extraction,
training, metrics and rendering. Use one central phase array throttled%2, or two
serialized lanes; multiple arrays each%2 do not enforce a global limit.
CPU preparation, bulk trace analysis, collection and report building also use
ml_at_uva and a verified CPU partition. Short metadata checks may use the login
node; no sustained training/scoring, teacher extraction or bulk audit there.

DAG per phase: CPU prepare/spec+input lock -> GPU correctness probes -> CPU
correctness gate -> frozen GPU scientific array -> GPU metrics if not included
-> CPU collect/audit -> master phase decision. Dependency gates use correctness,
not favorable images. No downstream scientific phase is submitted before its
parent evidence gate has a written decision. Avoid prequeueing unused experiments.

Runtime/limits: each full fit1h INCLUDING evaluation; each U3 local fork6min;
short probes within phase allowances. CPU gate jobs have declared resource/time
requests in the manifest. Shared native prefixes, teacher extraction and failed
jobs consume the phase budget. Common5M Gaussian resource abort applies to all
methods as a resource safeguard, never as an algorithmic population cap. Freeze
feasibility resolution before quality; if a valid recipe cannot run, report a gap.

| Phase | Final fits | Short scientific forks | Correctness probes (max) | GPU-hour ceiling |
|---|---:|---:|---:|---:|
| U1 | 0 | 0 | 0 | 0 |
| U2 | 64 | 0 | 8 | 68 |
| U3 | 32 | 40 | 4 | 38 |
| U4 | 144 | 0 | 8 | 150 |
| U5 | 60 | 0 | 4 | 64 |
| U6 | 0 | 0 | 0 | 10 |
| Maximum if every gate opens | 300 | 40 | 24 | 330 |

These are PLANNING CEILINGS, not currently submitted work, expected actual cost,
sample-size power guarantees or a need to exhaust the budget. Actual costs and
remaining caps are recorded after every phase. The plan stops early on a gate
failure; no swapping a valid negative run or extending sample size by quality.

Execution states per task: NOT_RELEASED, READY, SUBMITTED, RUNNING, COMPLETE_VALID,
INVALID_CORRECTNESS, RESOURCE_ABORT, INFRA_FAILURE, NOT_RUN_GATE_CLOSED.
One versioned infrastructure recovery per phase may retry a technically invalid
task only within the phase cap, retaining its original ID/failure and receipt.
A valid unfavorable result is never retried. No silent seed/scene substitutions.

Each phase ends with DECISION.md, RESULTS.json, COST_AUDIT.json, scheduler receipts,
remaining-task list and local_artifacts/session_handoffs/U<phase>-<task>.md.
The master updates GOALS/PLAN; workers only edit assigned files. Separate sessions
receive phase, owned files, cap, prerequisites and done criteria. No subagents are
spawned unless explicitly requested. User status questions do not replace the
active task; later explicit design decisions can amend future unopened phases.

## Current board — 6 November 2026

U0 COMPLETE: literature review and source snapshots.
Plan design COMPLETE: roots, archived history, manifests, budgets and stopping rules.
U1 READY: first next action is novelty/source/data audit and child specs.
U2–U6 NOT_RELEASED: no new scientific jobs or correctness probes submitted.
Scheduler inspection found only unrelated interactive job22551300 (ood_vscode,
ml_at_uva); it is left untouched. Do not infer future scheduler state from this note.

> **Master update, 6 November 2026:** This original board is superseded by
> `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/U1_DECISION.md`.
> U1 is closed with `INFRASTRUCTURE_OR_DATA_GAP`; U2–U5 remain NOT_RELEASED.
> Six confirmation datasets are now acquired, but their camera/exposure lock,
> novelty/source audit and U3 event/tape implementation are incomplete. No new
> scientific fits or GPU correctness probes were submitted. The earlier U1/U6
> gap report predates the acquisition and is not the current decision. U6 is
> complete with terminal gap synthesis at
> `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u6/20261106_u1_gap_v2/`.

> **U1 reopened by user, 6 November 2026:** Continue the remaining U1 checks in
> order. The current novelty audit is
> `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/novelty_worker/NOVELTY_AUDIT_20261106_V2.md`.
> The broad guidance/count claim is too close to prior work; the narrow
> same-state typed-parent claim is plausible but not cleared. U2–U5 remain
> NOT_RELEASED. No jobs were submitted. The previous U1/U6 decision remains
> preserved as the prior attempt's terminal gap, not the current U1 status.
