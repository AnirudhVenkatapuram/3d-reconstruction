# Reliable Gaussian allocation: bounded research plan

Version1,5 November2026, before new pilot results. Primary direction authorized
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
- All GPU work: ml_at_uva/A6000; at most2 concurrent GPU jobs; common5M Gaussian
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
  correctness probes) are10/36/224 hours respectively, total270. At most2/6/8
  additional short correctness probes in those phases, with no quality selection.
  Stop at the cap; unused budget does not permit extra settings.

## R0 — archive and evidence lock

Deliver: archive old AGENTS/GOALS/PLAN, establish active artifact directory,
freeze this plan and verify final94 report/completion checksums; inspect scheduler
for duplicate work. Done: preserved SSAS history and94-fit evidence, new docs and
source manifest, current board identifying R1. No new scientific training.

## R1 — read-only diagnosis of existing runs

Use all60 AUTH-94 growth traces and all34 feature/control endpoints plus declared
seed42 discovery references. Required outputs:

1. All variants versus native/repeat and disabled/repeat; preserve capture,
   protocol, seed, exact targets and discovery/replication labels.
2. Full-trace first loss/count/camera differences, disagreement curves, operation
   divergence and population paths. Trace counts precede AFTER_TRAIN_ITERATION
   callbacks: a growth event at step1100 appears in the next trace count.
3. Uniform-quota identity; nonuniform mask/count changes; forced/optional split
   fractions; final ancestor concentration; recorded parent position/scale summaries.
   Any relationship to image quality is observational.
4. Feature/zero-gradient source-path audit, interactions and costs. Growth-only
   forks have beta0; do not explain them using feature-loss gradients.
5. Rank H1(adaptive selection amplifies small continuous differences), H2(map
   alignment provides useful information), H3(feature gradients change appearance
   and growth together). Separate evidence, unsupported claims and missing logs.

Done: all94 endpoints classified, all60 trajectories/lineages accounted for,
source routes pinned, missing evidence explicit and a written gate decision.

Advance only if full-state/camera checks make comparisons valid, native repeats
show decision/trajectory divergence, and existing data do not already isolate its
causal topology contribution. A harness-only bug must be resolved before a general
3DGS claim. If no testable mechanism remains, finish at R5 with no-go.

## R2 — topology-replay causal pilot

Hypothesis: prescribing allocation history substantially reduces repeated-run
continuous divergence. This is a diagnostic intervention, not the new method.

Design: t02/t04 ×seeds42/43 ×four forks=16 short runs. Restore immutable actual-
native step1000 states and train1001–5000, native photometry, no feature/saliency
loss. Forks: adaptive recorder A; adaptive repeat B; A-history replay C; replay
repeat D. A records every duplicate/split/remove event. C/D prescribe its masks,
parent indexing, schedule and split randomness while retaining native optimization
and opacity resets. Do not transfer masks between independently initialized seeds.

Correctness: complete-state and first RGB/loss parity; exact replay event order,
counts, mask bounds, RNG and camera sequence; finite losses. Record any computation-
path limitations. Observe/discard native candidate masks where feasible. An invalid
replay is an infrastructure failure, not evidence for H1. Unit/probe checks must
pass before releasing the declared diagnostic forks.

Cap:16 scientific forks,30min each,10 total GPU-hours including at most2 short
correctness probes. One versioned correctness repair is allowed within that cap;
no scientific setting/seed replacement. No30k quality claims from these short runs.

Primary diagnostic: camera-aligned RMS loss disagreement for C/D versus A/B over
steps2001–5000; also show population/selection disagreements in all four cases.
Screening PASS: all replay invariants pass and disagreement falls by at least50%
in at least3/4 capture/seed cases. This is a pilot gate, not statistical generality.
Done: all forks accounted for, complete tapes/traces/audits and PASS/FAIL decision.
Fail goes to R5; never revise the margin after seeing results.

## R3 — one remedy and essential ablation

Entry: R2 PASS, then freeze one child spec before remedy scores. It must state
an actual rule/equation, deployment-available signals, exact settings and mechanism,
and contrast at least3 closest primary papers. A replayed successful baseline,
renamed EMA, visibility correction or generic attention score is not a novelty
argument. Prior depth-routing controls must not be misrepresented as untested.

Pilot: t02/t04 ×seeds42/43/44 ×five arms=30 final30k fits: native, native-repeat,
candidate, candidate-repeat and one mechanism-removing ablation. New common
frozen harness/inputs, correctness gates first. Cap:1h per final fit,36 total
GPU-hours including at most6 short correctness probes. Teacher cost is included.

Average the two repeats within each capture/seed before aggregation. PASS requires:
- Tail-DreamSim mean at least5% lower overall, improvement in both captures and
  at least4/6 capture/seed means lower than matched native controls.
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

Three initial seeds ×six scenes ×six arms=108 fits: native/native-repeat,
candidate/candidate-repeat and two relevant published methods, selected by the
mechanism and official implementation availability. Freeze exact recipes and
feasibility in the child spec. Cap:2h per final fit,224 total GPU-hours including
at most8 correctness probes. No tuning on these confirmation scenes/views.

Prospective success: overall tail gain≥5%, mean DreamSim deterioration≤0.005,
at least4/6 scene tail means improve, resources≤1.10×native and an informative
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

R0 in progress; R1 next. Master owns the initial phases. Record phase status,
evidence path, gate result, jobs and next eligible action here after each phase.
Historical instructions/SSAS plan: local_artifacts/project_state/
20261105_before_reliable_allocation_v1/. Child specs are immutable once run.
