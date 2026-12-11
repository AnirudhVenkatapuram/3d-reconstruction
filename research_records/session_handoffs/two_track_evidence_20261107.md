# AUTH-94 evidence handoff — 7 November 2026

Owner: `/root/evidence`. Status: COMPLETED scoped read-only audit; no jobs or
implementation changes. Scope is existing discovery evidence for both tracks;
this is not the master B1 decision or a frozen method specification. No root
Markdown or shared board was edited. Findings below use validation DreamSim,
lower is better, from archived aggregate JSON unless otherwise stated.

## Sources and coverage

- `local_artifacts/fsgr_research/20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.json`
  contains 94/94 completed/audited row records: growth_t02 30 held-out records
  (seeds 42/43/44, 5 validation images each), growth_t04 30 held-out records
  (same seeds, 15 validation images each), feature_interactions 32 records
  (t02, held-out and target-included reconstruction, seeds 42/43/44), and
  feature_graph_zero 2 t02 records (seed 42, one of each protocol).
- `local_artifacts/fsgr_research/20261105_94fit_completion_audit_v1/STATUS.json`
  records 94/94 scheduler COMPLETED and 94/94 verified complete, zero audit
  failures, and 1,540 rehashed scored PNGs. This is a completed campaign audit,
  not 94 independent replications of any one setting or 94 independent scenes.
- `local_artifacts/fsgr_research/20261105_94fit_completion_audit_v1/HELDOUT_AVERAGES.json`
  adds seed-42 feature evidence from the prior completion study. Its all-three
  feature mean combines old seed-42 discovery with two later seed 43/44 fits;
  retain that selection history. Do not silently substitute this 3-seed mean
  for a 2-seed replication or conflate it with target-included reconstruction.
- `local_artifacts/fsgr_research/20261105_reliable_allocation_v1/r1/FINDINGS.md`
  and `r2/DECISION.md` are later audits/interventions. Their native-only effects
  are training-loss evidence, not held-out quality effects from feature guidance.
- Historical implementation of feature arms:
  `github/jhapl-nerf/fsgr/scripts/complete_component_interactions.py:14` and
  the frozen runner below. Weighted `l1_only` means saliency-weighted RGB with
  lambda 1, not ordinary photometric L1; `density_only` uses density=2.0.

## Precise discovery contrasts and limits

### Repeat noise without feature guidance

Native versus native_repeat, held-out DreamSim by seed (native, repeat):

| Capture | 42 | 43 | 44 |
|---|---|---|---|
| t02 | 0.252397, 0.265921 | 0.266633, 0.283107 | 0.327065, 0.329910 |
| t04 | 0.419996, 0.401427 | 0.370224, 0.420933 | 0.383924, 0.374979 |

These are matched labels/settings, not interchangeable repeated outcomes. R1
verified common starting states and camera sequences, and first observed a
population difference at step 1101 in all six pairs. Trace counts precede the
AFTER_TRAIN_ITERATION callback, so do not shift growth timing incorrectly.
Feature-only improvements must be compared with this nuisance variation, not
assumed entirely due to feature gradients or dismissed as all noise.

### Spatial guidance: capture average differs; seed consistency is limited

`quota_attention - quota_shifted` DreamSim is, respectively for seeds 42/43/44,
`+0.016323, +0.001481, -0.030329` on t02 (mean about -0.004175), and
`+0.037175, +0.021135, +0.056779` on t04 (mean about +0.038363). Negative favors
aligned attention. Thus t02's mean direction is driven by one seed; t04 favors
shifted in all three seed comparisons. These are descriptive discovery contrasts
between adaptive policies, not proof of a genuine capture-level sign reversal.
Current-state quotas do not prescribe identical complete population trajectories
or effective capacity across independent runs. No significance claim follows.

### Feature interactions: one seed supports a hypothesis, not a mechanism

At t02 seed42 with held-out validation, `l1_only` and its repeat are 0.255839
and 0.288000, while `l1_feature` is 0.312437. Comparing that one feature run to
the two-control average gives +0.040518 (worse). `density_only` and its repeat
are 0.350260 and 0.378860, while `density_feature` is 0.325791: -0.038769 (better)
relative to the two-control average. The exploratory difference of these changes
is about -0.079287. Both feature interaction arms lack a corresponding second
execution repeat; they are one capture, one seed, and use different component
settings. The single-run variations preclude a strong interaction or causal claim.

At t02 seeds 43/44, mean `feature_b1e5` is 0.267384, versus native 0.295032,
native_repeat 0.288734, disabled 0.283401, disabled_repeat 0.282320. For seed 43
the feature value is 0.263361 vs disabled/repeat 0.286179/0.308834; for seed 44
it is 0.271407 vs 0.280623/0.255806, so its advantage is not robust to choosing
the disabled replicate in the second seed. These are separate executions and no
held-out confirmation on a different site. Feature-graph-zero is available only
for t02 seed42 (DreamSim 0.267564); it is not a complete matched graph control.

The earlier seed42 feature-only validation value is 0.310540; its inclusion
with later seed43/44 gives 0.281769 for feature, 0.285776 native and 0.292280
disabled. These numbers come from `HELDOUT_AVERAGES.json`, including a referenced
different prior run. Do not pick either this mean or the 43/44-only mean to make
the outcome look favorable; report both with their selection/provenance history.

### Replay and failed remedy

R2 restored complete native state and imposed joint history (parent/masks,
operation order/counts/split RNG), lowering training-loss RMS divergence by
78.66%, 74.39%, 60.98%, 60.54% in four t02/t04 x 42/43 cases. Its endpoint is
training-loss RMS steps 2001–5000; no held-out feature-route quality evidence.
R3/JRTG remains failed and closed; no remediating experiment is implied here.

## Important feasibility issue: historical live-feature cost

On the 30k-step held-out feature-interaction fits, historical
`component_audit.json` reports feature-on process elapsed times:

| Arm / seed | seconds | hours |
|---|---:|---:|
| l1_feature / 42 | 45,611.0 | 12.67 |
| density_feature / 42 | 42,063.6 | 11.68 |
| feature_b1e5 / 43 | 42,141.7 | 11.71 |
| feature_b1e5 / 44 | 42,005.4 | 11.67 |
| feature_graph_zero / 42 | 41,572.9 | 11.55 |

Every entry reports 30,000 feature-active steps and actual NVIDIA RTX A6000.
The no-feature held-out arms above reported roughly 800–1,237 seconds. This is
not a measurement of the proposed C10/B2 implementation: the new start point,
feature path, caching and backend may differ and must be measured.

Critically, `seconds` is **process wall-clock duration, not Slurm allocated GPU
time**. In the frozen archived source
`local_artifacts/fsgr_research/20261101_feature_interactions_replication_v1/source/scripts/run_validation_budget_components.py:380`,
`started = time.monotonic()` precedes `runpy` invocation of the 30k runner;
line 393 records `time.monotonic() - started` with `--execute --skip-eval`.
It includes the runner/process overhead and training, excludes separate
validation scoring, and does not directly reveal `AllocTRES` or GPU duty cycle.
Scheduler accounting is needed for billed allocated GPU-hours. Nevertheless,
the wall time itself is well beyond the current 1-hour-per-fit allowance.

The proposed 48-fit B2 and later 30k phases require a timed, fully
representative live-feature GPU correctness/feasibility probe, including
matched teacher targets and the new extra-gradient computations, plus validation
cost and teacher extraction. Do not promise that caching fixes this: matched GT
is recomputed live in the audited path, and caches/weight hashes need audit.
Probe wall time, Slurm allocation, teacher initialization/extraction, memory,
feature active-step count, and state/gradient parity. A short probe extrapolation
must state its assumptions and verify population-dependent scaling. If the
actual frozen recipe cannot finish inside B2 phase and per-fit limits, report
resource/feasibility gap; only a new prospective master design may revise it.

## Candidate recommendations

1. **Track A:** C10 is a principled predeclared candidate to test, since it keeps
   feature parameter gradients while excluding their direct use by ADC. AUTH-94
   contains no validated C10 controlled fit; no historical result establishes
   its superiority over native or full FSGR. If chosen, compare against actual
   native, full FSGR and component-removing/sham controls on frozen independent
   scenes, with cost and exposure. An ablation alone is not automatically novel.
2. **Track B:** The seeded interaction example above motivates the planned
   feature-route-by-map test but does not establish its answer. The historic
   seed42 weighted-L1 comparison and beta=1e-5/density=2.0 are not the new
   fixed off/aligned map-strength 0.25 factorial; claim transfer only after tests.
3. **Minimum prior art check:** prior U1 audit at
   `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/SOURCE_AUDIT.md`
   says the ordinary beta=0 bypasses the teacher graph and is not C00; old sham
   only checked zero RGB gradient and does not prove equal extra-backward work.
   The feature objective is mean cosine distance plus mean squared token error,
   distinct from the normalized residual objective. No current source audit
   establishes full C10/C11 same-state gradient parity on the actual GPU trainer.

## Scheduler, next step, and decision boundary

Read-only `squeue` at audit time showed only unrelated interactive job 22605888
under ml_at_uva; it was untouched. No jobs were submitted. Parent owns phase
decision, source/data integration and budget. Continue B1; do not release B2 or
the separate method matrix based solely on this report. Recheck live scheduler
and sacct before any authorized submission.
