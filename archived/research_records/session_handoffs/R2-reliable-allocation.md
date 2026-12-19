# R2 reliable allocation execution handoff

Owner master/root. Date 5 November 2026. Status SUBMITTED_CORRECTNESS_GATED.
Read root AGENTS/GOALS/PLAN then active r2/DECLARATION.json and execution receipts.
Active: local_artifacts/fsgr_research/20261105_reliable_allocation_v1/.

33 CPU tests passed with native ns2 gsplat selected (pytest imported as a test-only
fallback after installed ns2 packages; compute workers use PYTHONNOUSERSITE=1).
Frozen sources per capture include the derived unchanged-native training worker,
topology tape and orchestrator. Exact initial state/first RGB/loss must match.

Jobs: t02 recorder array22525596 tasks0/4, first replay22525597 task2,
CPU gate22525598; t04 recorder22525599, first replay22525600, gate22525601.
All ml_at_uva, GPU A6000; at most2 GPU jobs. Gate releases remaining tasks
1/3/5/6/7 per capture only on exact replay/camera/lineage proof. Collectors then
write joint r2/RESULTS.json. No metric/quality selection and no auto method pilot.

Current scientific budget16 short forks, 30min limits, total10 GPU-hours with
at most2 additional correctness probes. One versioned correctness recovery allowed;
never mutate frozen sources or delete failed outcomes. A failed scientific gate
stops this direction at R5. R3 needs PASS plus a concrete novelty-checked design.

Next: inspect squeue/sacct and logs. Pending dependencies are not failures.

Update: both seed42 replay correctness gates PASSED. Six scientific forks
complete. Remaining arrays22525706/22525707 released, collectors22525708/22525709.
No repair/probe used. Scientific reduction gate remains pending.

## Final update: COMPLETE, PASS_TO_R3_DESIGN

All16 declared forks and both collectors completed, zero failures. Source/input,
state/first-forward, event/mask/count/RNG/camera/ancestry audits pass. Endpoint
independently reproduced by the frozen diagnostic script. Fixed black backgrounds
confirmed in all16 saved native configs. No repairs/probes used. Cost1567 allocated
GPU-seconds (0.435GPU-hours). Cost and mask/source proofs: r2/COST_AUDIT.json and
COMPLETION.json. The launch receipts are preserved; use COMPLETION/STATUS for
current status rather than their earlier submission-state strings.

RMS reductions: t02seed42 78.66%, seed43 74.39%; t04seed42 60.98%, seed43 60.54%.
All four pass the locked50% screen. Interpretation/limits: r2/DECISION.md.
Diagnostic figure: r2/diagnostics/replay_diagnostics.png/.pdf. Replay controls a
joint history including split RNG; it is not a deployable method. RMS reduction
is not variance explained, a DreamSim improvement, or a geometry claim.

R3 entry passed; design remains in progress. Read r3/DESIGN_REVIEW.md and
RELATED_WORK*.md for constraints/close prior work. No R3 candidate, child spec,
implementation or training is frozen. Next eligible action: finish one concrete
rule and mechanism ablation, establish a defensible distinction from primary
methods, freeze child spec, then correctness probes and declared30-fit pilot.
No research jobs remain; do not rerun R2 or activate parked alternatives.
