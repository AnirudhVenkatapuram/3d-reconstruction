# R3 frozen remedy formulation: joint refinement trust gate

5 November 2026. Frozen before correctness probes or candidate quality outcomes.
Working identifier JRTG; not a publication/novelty or performance claim.
R2 entry: PASS_TO_R3_DESIGN. One formulation only; no alternative threshold sweep.

## Rule

Let G be the current native field after the optimizer update, immediately before
an eligible refinement callback. T(G) is the complete native clone/split/prune
batch from that state, with native masks, ordering and split RNG. Keep native
photometric optimization, proposal criteria, statistics reset and opacity resets.

Use two deterministic renderer-training anchor views A_t. For each v, render
R_v(G) and R_v(T(G)) at the current training resolution and SH degree, with the
same black background and valid mask. Define

    E_v = mean |R_v(G) - I_v|
    D_v = mean |R_v(T(G)) - R_v(G)|
    q_t = max_{v in A_t} D_v / max(E_v, 1e-6).

Accept the entire batch iff q_t <= 0.25. Otherwise restore the pre-batch Gaussian
parameters, optimizer bindings/moments, strategy statistics/lineage and RNG,
then continue the normal native statistics reset and opacity-reset schedule.
Rejected proposals are discarded, not searched again; no backtracking, alternative
parent ranking, new losses, teacher, attention map or extra learning rate.

This all-or-none joint decision measures actual alpha-composited rendering change,
including interactions between simultaneous edits. It does not demand immediate
loss reduction, which could block useful capacity increases. By triangle inequality,
on the two probes only, an accepted batch satisfies

    E_v(after) <= E_v(before) + 0.25 max(E_v(before), 1e-6).

This is a bound on RGB L1 displacement at measured views, not a guarantee about
SSIM, DreamSim, geometry, later optimization or unobserved views. Native opacity
resets happen outside the gate and remain uncontrolled. Rejection may retain bad
primitives or prevent useful births; a degenerate underfit model must fail the
predeclared quality/resource gates rather than count as improved reliability.

## Available signals and deterministic anchors

Only fitting RGB, fitting masks, fixed training cameras and the current field.
No validation/test RGB or camera-context teacher is used in the gate. Calibration
exposure is inherited and separately disclosed from renderer-training exposure.
For N training views in datamanager order, event e=floor(step/refine_every):
choose i=(37e) mod N and j as the first index maximizing squared camera-center
distance from i. N>=2; ties resolved by ascending index. No queue is consumed and
no new RNG draw chooses probes. Both native current settings/poses are retained.
Pilot starts after the same immutable native0–1000 prelude as the matched controls;
1001–29999 is newly trained, giving30k logical steps with a shared native prelude.

## Essential ablation and arms

Per capture/seed: actual native, native-repeat, gate, gate-repeat, unbounded.
Unbounded executes exactly the same snapshot, two-view preview and proposal path,
but commits every finite proposal (threshold infinity). It removes the gate while
controlling preview/transaction overhead. All arms remain actual SplatfactoModel.
The removal contrast identifies the consequence of gating, not an isolated
semantic signal or superiority over a matched-smaller-population baseline.
That attribution limitation must be reported; reduced capacity is part of this rule.

Unbounded must match the native complete refine operation at an identical state
and RNG in a within-process canary proof. Repeated independent trajectories need
not be bit-identical. Snapshots must restore parameter objects, optimizer state,
strategy and RNG exactly on forced rollback. Probes must not consume camera queues,
change model step/training mode/info, or retain gradients. No teacher preparation.

## Closest primary methods and design distinction

- [3DGS²-TR](https://arxiv.org/html/2602.00395v1), §4.2/Algorithm1:
  clips continuous optimizer increments by parameter-wise Hellinger-based radii.
  JRTG retains Adam and instead accepts/rejects a discrete joint topology batch
  using measured composited images. Trust regions themselves are established.
  The current official repository also offers modified densification; no blanket
  claim that its code never densifies is made.
- [Unified Loss-Aware Density Control](https://arxiv.org/html/2611.02044v2),
  §4.2–4.4, AppendixE: per-primitive Taylor surrogates choose position/scale splits,
  clones and opacity decay. The paper explicitly notes that cross-Gaussian effects
  are not explicitly modeled. JRTG measures the finite combined native operation
  after compositing, preserves native proposal construction, and bounds disruption
  rather than predicting each primitive's independent objective benefit.
- [SAD-GS](https://arxiv.org/html/2604.28016v1), §3.3–3.5:
  projected-extent/frequency ratios, an80% view-consistency criterion and anisotropic
  grid subdivision determine refinement. JRTG uses neither frequency maps nor
  axis-specific proposals; its two-view measurement is a nonlinear batch guard.
- VMV2026 variance/displacement consistency and current reliability/scale-anchor
  work remain relevant abstract-level overlaps (see parent RELATED_WORK*.md).
  No generic reliability, multiview consistency or stability concept is claimed new.

Targeted searches for topology/densification trust regions, rollback, line search
and before/after rendering found the continuous optimizer and local-surrogate
papers above. Absence from that search is not proof of novelty. The limited,
concrete distinction is sufficient for a bounded method pilot; main-conference
novelty still requires fuller review and independent positive results.

## Frozen experiment and gates

Two captures t02/t04 × seeds42/43/44 × five arms =30 final fits, with all negatives.
Six correctness probes: t02/t04 × seed42 × native/gate/unbounded, train1001–2200;
no validation/DreamSim scoring in probes. No extra scientific fork. Each final fit
is capped at1hour; total R3 GPU-wall budget36hours including probes, max2concurrent
A6000, ml_at_uva, common5M resource abort including proposals. No reruns by quality.
A versioned infrastructure fix can consume remaining declared probe capacity only;
if all six probes are consumed, an invalid gate ends as an infrastructure gap.

Use the same validation targets as existing discovery. No reporting-test tuning.
Primary endpoint: mean of worst ceil(.2N) validation-view DreamSim per run.
Average native/repeat and gate/repeat within each capture/seed, then equal six
case weights. PASS: >=5% tail reduction overall, both capture means improve,
>=4/6 cases improve; overall DreamSim deterioration<=.005, neither capture>.01;
mean final population and total preparation/training time<=1.10 native. Unbounded
must have worse overall tail than gate for the removal contrast to weaken benefit;
otherwise attribution is unresolved. Report raw ablation and all repeat dispersion.
Keep PSNR/SSIM/LPIPS, per-view metrics, peak memory, time, counts and gating events.

Training time includes startup/full-state restoration, previews, proposal and
rollback work; no teacher cost. Record shared historical native prelude separately.
Allocated GPU time (including evaluation) is additionally reported for campaign cap.
The common prelude is reused in every arm, not new per-run work in this campaign;
excluding this same positive constant is conservative for the upper runtime ratio.
Confirmation, if and only if R3 passes, uses the separate locked R4 plan.

## Implementation gates before final fits

CPU tests: rollback restores tensor values/objects, optimizer state and RNG; native
commit equivalence; accepted displacement bound; invalid/NaN decisions fail closed;
paired-view selection deterministic and distinct. GPU probes: original full-state
first RGB/loss equality; native within-state unbounded identity; forced roundtrip
restore; preview RGB matches the native result to fixed atol1e-6/rtol1e-5 where
applicable; input/queue/RNG/mode/step/info preservation; finite losses and audits.
All six tasks accounted for before any full fit releases; never use quality to gate.
