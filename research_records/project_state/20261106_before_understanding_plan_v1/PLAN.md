# Paper 2 master plan: current literature/design scope

6 November 2026 master decision: the user selected an understanding-centered
paper and requested an internet literature review before more experiments.

U0 COMPLETE (zero fits): compare the three directions; examine primary work on
densification/guidance/failure mechanisms; identify closest overlap and candidate
novelty; connect existing evidence to unresolved claims. Deliverable:
github/jhapl-nerf/papers/paper2/UNDERSTANDING_LITERATURE_REVIEW_20261106.md.
Source snapshots/hashes: local_artifacts/fsgr_research/
20261106_understanding_literature_v1/SOURCE_MANIFEST.json.

U0 conclusion: CoR-GS already connects densification randomness, disagreement and
error; generic variability is insufficient novelty. The candidate scope is causal
separation of useful guidance information, continuous optimization and allocation
history/resource effects on held-out quality and failure risk. This remains a
question, not an established result or a verified novelty claim.

Next eligible design work: audit closest implementations, select one falsifiable
claim, and write a new bounded protocol with controls, independent-scene evidence,
endpoints, costs and stopping rules. No experimental specification or GPU budget
for this new direction is active. A winning new method is not mandatory for the
understanding contribution. Structural preservation and sparse-view efficiency
remain parked. Preserve the closed cycle below and its scientific NO_GO.

# Closed reliable-allocation method cycle: immutable scientific plan and decisions

Version 1, 5 November 2026, before new pilot results. Primary direction authorized
by the user: reliable allocation for held-out reconstruction. Structural
preservation and image efficiency remain parked alternatives.

## Objective and done

Determine which discrete allocation decisions amplify numerical/guidance changes
into failures, then test one targeted remedy. End this cycle with either a
supported main-conference candidate and reproducible evidence package, or a
specific negative/no-go decision. Acceptance and winning every run are not done
criteria. Do not keep modifying settings until an experiment wins.

One mechanism pilot and one remedy formulation are allowed. Confirmation follows
only a passing pilot. A scientific FAIL proceeds directly to terminal synthesis;
a documented correctness recovery stays within the same phase cap.

## Global invariants

- Preserve AUTH-94 and all earlier raw artifacts. Freeze new source/input/recipe
  identities and child specifications before their outcomes exist.
- All GPU work: ml_at_uva/A6000; at most 2 concurrent GPU jobs; common 5M Gaussian
  resource abort. No quality-based reruns, hidden failures or point caps.
- Discovery uses existing t02/t04 validation. Held-out RGB is excluded from
  fitting/teacher context; disclose calibration exposure. No reporting-test tuning
  or optimization of test-view latents. Dense recreation is a separate protocol.
- New prospective primary quality endpoint: mean DreamSim over each run's worst
  20% of evaluated views (ceil(0.2N),at least1), then equal weights per seed/scene.
  Also retain overall DreamSim, PSNR/SSIM/LPIPS, counts, memory and total training
  plus teacher-preparation cost. Historical success definitions stay unchanged.
- Numeric screening margins below are engineering decisions for this bounded
  cycle, not venue rules, significance thresholds or retrospective claims.
- Maximum scientific runs:16 short mechanism forks +30 final remedy-pilot fits
  +108 independent confirmation fits. Phase GPU-wall-time caps (including
  correctness probes) are10/36/224 hours respectively, total270. At most 2/6/8
  additional short correctness probes in those phases, with no quality selection.
  Stop at the cap; unused budget does not permit extra settings.

## R0 — archive and evidence lock

Deliver: archive old AGENTS/GOALS/PLAN, establish active artifact directory,
freeze this plan and verify final94 report/completion checksums; inspect scheduler
for duplicate work. Done: preserved SSAS history and94-fit evidence, new docs and
source manifest, current board identifying R1. No new scientific training.

## R1 — read-only diagnosis of existing runs

Use all 60 AUTH-94 growth traces and all 34 feature/control endpoints plus declared
seed42 discovery references. Required outputs:

1. All variants versus native/repeat and disabled/repeat; preserve capture,
   protocol, seed, exact targets and discovery/replication labels.
2. Full-trace first loss/count/camera differences, disagreement curves, operation
   divergence and population paths. Trace counts precede AFTER_TRAIN_ITERATION
   callbacks: a growth event at step 1100 appears in the next trace count.
3. Uniform-quota identity; nonuniform mask/count changes; forced/optional split
   fractions; final ancestor concentration; recorded parent position/scale summaries.
   Any relationship to image quality is observational.
4. Feature/zero-gradient source-path audit, interactions and costs. Growth-only
   forks have beta0; do not explain them using feature-loss gradients.
5. Rank H1(adaptive selection amplifies small continuous differences), H2(map
   alignment provides useful information), H3(feature gradients change appearance
   and growth together). Separate evidence, unsupported claims and missing logs.

Done: all 94 endpoints classified, all 60 trajectories/lineages accounted for,
source routes pinned, missing evidence explicit and a written gate decision.

Advance only if full-state/camera checks make comparisons valid, native repeats
show decision/trajectory divergence, and existing data do not already isolate its
causal topology contribution. A harness-only bug must be resolved before a general
3DGS claim. If no testable mechanism remains, finish at R5 with no-go.

## R2 — topology-replay causal pilot

Hypothesis: prescribing allocation history substantially reduces repeated-run
continuous divergence. This is a diagnostic intervention, not the new method.

Design: t02/t04  × seeds42/43  × four forks=16 short runs. Restore immutable actual-
native step 1000 states and train 1001–5000, native photometry, no feature/saliency
loss. Forks: adaptive recorder A; adaptive repeat B; A-history replay C; replay
repeat D. A records every duplicate/split/remove event. C/D prescribe its masks,
parent indexing, schedule and split randomness while retaining native optimization
and opacity resets. Do not transfer masks between independently initialized seeds.

Correctness: complete-state and first RGB/loss parity; exact replay event order,
counts, mask bounds, RNG and camera sequence; finite losses. Record any computation-
path limitations. Observe/discard native candidate masks where feasible. An invalid
replay is an infrastructure failure, not evidence for H1. Unit/probe checks must
pass before releasing the declared diagnostic forks.

Cap: 16 scientific forks,30min each,10 total GPU-hours including at most 2 short
correctness probes. One versioned correctness repair is allowed within that cap;
no scientific setting/seed replacement. No 30k quality claims from these short runs.

Primary diagnostic: camera-aligned RMS loss disagreement for C/D versus A/B over
steps2001–5000; also show population/selection disagreements in all four cases.
Screening PASS: all replay invariants pass and disagreement falls by at least50%
in at least 3/4 capture/seed cases. This is a pilot gate, not statistical generality.
Done: all forks accounted for, complete tapes/traces/audits and PASS/FAIL decision.
Fail goes to R5; never revise the margin after seeing results.

## R3 — one remedy and essential ablation

Entry: R2 PASS, then freeze one child spec before remedy scores. It must state
an actual rule/equation, deployment-available signals, exact settings and mechanism,
and contrast at least3 closest primary papers. A replayed successful baseline,
renamed EMA, visibility correction or generic attention score is not a novelty
argument. Prior depth-routing controls must not be misrepresented as untested.

Pilot: t02/t04  × seeds42/43/44  × five arms=30 final30k fits: native, native-repeat,
candidate, candidate-repeat and one mechanism-removing ablation. New common
frozen harness/inputs, correctness gates first. Cap: 1h per final fit,36 total
GPU-hours including at most6 short correctness probes. Teacher cost is included.

Average the two repeats within each capture/seed before aggregation. PASS requires:
- Tail-DreamSim mean at least 5% lower overall, improvement in both captures and
  at least 4/6 capture/seed means lower than matched native controls.
- Overall mean DreamSim deterioration≤0.005 absolute; neither capture worse>0.01.
- Mean final count and total preparation/training time each≤1.10×native; no hidden
  resource failures or uniformly poor outputs disguised as reduced variability.
- Removing the proposed mechanism weakens its benefit. Otherwise attribution is
  unresolved and does not pass this mechanism-based route.

Done:30-row result/audit, full negatives/costs and PASS/FAIL/unresolved decision.
No second candidate/weight sweep in this cycle. Scientific non-pass goes to R5.

## R4 — locked independent-scene confirmation

Entry: R3 PASS and frozen method/endpoints/baselines. Six prospective scenes:
Mip-NeRF360 bicycle/garden/room; Tanks&Temples train/truck; DeepBlending playroom.
Check availability and standard splits before scoring. Any substitution needs a
recorded data reason before outcomes; use strong standard initialization rather
than only random-initialized WRIVA.

Three initial seeds  × six scenes  × six arms=108 fits: native/native-repeat,
candidate/candidate-repeat and two relevant published methods, selected by the
mechanism and official implementation availability. Freeze exact recipes and
feasibility in the child spec. Cap: 2h per final fit,224 total GPU-hours including
at most8 correctness probes. No tuning on these confirmation scenes/views.

Prospective success: overall tail gain≥5%, mean DreamSim deterioration≤0.005,
at least 4/6 scene tail means improve, resources≤1.10×native and an informative
comparison against published methods. Report uncertainty at scene/run level;
correlated views are not independent replicates. Every-scene/metric wins are not
required. Failure or contradictory mechanism evidence goes to R5.

Done: every declared task accounted for, independent audit, figures/visual review,
complete cost/negative-outcome tables and fixed confirmation decision. Do not
increase scenes/seeds opportunistically to change that decision.

## R5 — terminal synthesis and stopping point

Deliver a reproducible package: claim/evidence matrix, protocol, code/configs,
controls, figures, costs, limitations and a main-conference manuscript outline
(full working draft if R4 passed). Authors pending; no external submission.

Record one terminal outcome:
- SUPPORTED CANDIDATE: declared mechanism/remedy/confirmation criteria pass;
  package ready for manuscript and novelty review, not guaranteed acceptance.
- NO-GO: identify the failed hypothesis/gate, retain useful findings and stop
  experiments in this direction. Alternatives require a new design decision.
- INCOMPLETE INFRASTRUCTURE/DATA: identify missing evidence/exhausted cap; do not
  disguise this as scientific rejection or completion of the research objective.

Stop after the terminal package. New mechanisms, larger caps, alternative
experiments and external submission are outside this cycle.

## Execution log

R0 COMPLETE: history and evidence lock preserved; no duplicate research jobs.
R1 PASS_TO_R2: all 94 endpoints and60 full trajectories/lineages audited; all 60
full-state/first-forward proofs and six prefix file pairs verified. See active
r1/FINDINGS.md, STATE_SOURCE_AUDIT.json and ALL_CONTROL_CONTRASTS.json.
R2 PREPARED: exact topology-tape implementation and frozen child specifications
under active r2/. First recorder/replay release is correctness-gated.
Master owns these phases. Record jobs and gate decisions here after each phase.
Historical instructions/SSAS plan: local_artifacts/project_state/
20261105_before_reliable_allocation_v1/. Child specs are immutable once run.

R2 submission: t02 record array22525596, first replay22525597, gate22525598;
t04 record array22525599, first replay22525600, gate22525601. All ml_at_uva;
per-capture arrays serialize GPU work, limiting global GPU concurrency to2.
33 native-environment CPU checks passed before submission. No quality scores
are evaluated in this diagnostic. See active STATUS.json and r2 execution receipts.

R2 correctness PASS for both capture seed42 replays; event/count/RNG/camera/
final-ancestry invariants matched. Remaining ten forks released within the frozen
16-fork design (22525706/22525707; collectors22525708/22525709). No repair used.

R2 COMPLETE, PASS_TO_R3_DESIGN:16/16 native forks; all replay invariants passed.
RMS reductions t02s42/s43:78.66%/74.39%; t04s42/s43:60.98%/60.54%.
Four of four pass the frozen50% screen (three required). Cost1567 GPU-seconds,
0.435 GPU-hours; no additional probe/recovery. See active r2/DECISION.md,
PROTOCOL_AUDIT.json, COST_AUDIT.json and diagnostics/. Collectors22525709(t02)
and22525708(t04) completed; no research jobs remain. This is joint-history
mediation evidence, not held-out quality or a deployable remedy.
R3 DESIGN_IN_PROGRESS: active r3/DESIGN_REVIEW.md records measured constraints,
close prior work and required rule/ablation/spec before any new fit. No remedy
is frozen or submitted. Primary gates/budgets above remain unchanged.

R3 DESIGN PASS_TO_CORRECTNESS: single joint-refinement trust gate, threshold0.25,
two deterministic fitting-camera probes, all-or-none native grow/prune transaction.
Native optimizer/statistics resets/opacity resets retained. Unbounded ablation
removes only acceptance predicate, retaining preview/transaction work. Spec frozen
before outcomes at active r3/METHOD_SPEC_v1.md; closest primary distinctions and
limits recorded there. Eight CPU checks pass; child sources/inputs frozen under
r3/campaign_v1/. Six seed42 native/gate/unbounded probes across two captures must
all pass globally before releasing30 final fits. No quality-based release/stopping.

R3 canary submission:22527167(t02),22527168(t04), global verifier22527169.
All ml_at_uva/A6000, per-capture serialization, max2 GPU jobs. Full30 remain
correctness-gated; no validation score is used in canary decisions.

R3 correctness COMPLETE, PASS6/6: exact preview RGB (zero difference), original
state/first-forward, forced rollback and within-state native-operation equivalence.
Eight CPU checks also pass. All six declared short-probe slots consumed; no repair
or additional probe used. Global gate22527169 released full arrays22527416(t02)
and22527417(t04),15 fits each, max2 concurrent A6000. Global collector22527418
waits for both arrays. The method/source/inputs/gates stay frozen. No R3 quality
outcome has been used to change the design. See active r3/campaign_v1/
CORRECTNESS_RELEASE_RECEIPT.json. Next: complete/audit30 fits; no new sweep.

## Final execution decision — 6 November 2026

R3 COMPLETE, SCIENTIFIC FAIL / NO_GO: all30 fits and the collector completed,
zero resource/infrastructure failures. Separate audit recomputes the unchanged
primary, mean, capture, runtime, population and ablation gates. Tail DreamSim:
0.565992751 native ->0.591064057 gate (+4.43%); whole mean0.344512307 ->0.458602319
(+33.12%). Three of six case tails improve; both capture tail means worsen.
PSNR/SSIM improve while LPIPS worsens. Runtime/population gates pass; all quality/
ablation gates fail. All six t02 gate runs reject131/131 proposals. T04 gate
acceptance is repeat-sensitive. No threshold/recipe adjustment or extra fit follows.

R4 NOT_RUN: failed R3 entry gate; zero independent-confirmation fits submitted.
R5 COMPLETE, terminal NO_GO: active r5/20261106_terminal_v1/ contains the audit,
all images/CSV tables/figures, claim/evidence matrix, source/spec copies, protocol,
AI-only visual observations and manuscript outline/readiness decision. All600
scored PNG hashes,300 canonical GT pixel checks,30 checkpoint hashes and869,970
trace rows verify; every logged gate decision matches the frozen criterion.
Functional offline-viewer JS checks cover6cases/60views/360image slots. No human
ratings or true-geometry measurements were added.

R3 allocated GPU cost5.554h including six correctness probes/30 fits/evaluation;
R2 cost0.435h. All GPU tasks completed under ml_at_uva/A6000 with maximum2concurrent.
Closure CPU bookkeeping jobs22546954/22548583/22549657 completed under ml_at_uva.
The bounded cycle is DONE with publication objective unmet. No active jobs or
remaining automatic action; preserve the negative decision. Another formulation,
new sweep/cap or parked alternative requires a new master/design decision.
