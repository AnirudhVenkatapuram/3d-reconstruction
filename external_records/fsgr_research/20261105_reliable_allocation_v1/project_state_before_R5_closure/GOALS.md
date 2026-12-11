# Research goals and current state

Updated 5 November 2026. Master: original project conversation. Read AGENTS.md
and PLAN.md. The user authorized sequential work within the plan and its caps.

## Primary objective and completion

Identify a reproducible mechanism linking Gaussian allocation to held-out
reconstruction failures, then evaluate one targeted remedy. Aim for a main
conference contribution supported by a mechanism, a useful quality/reliability
tradeoff and independent confirmation. Keeping FSGR's name or VGGT is optional.

Done for this cycle: a reproducible evidence package with either a supported
candidate or an explicit no-go/infrastructure decision under PLAN. Acceptance,
a guaranteed gain, and winning every run are not completion conditions.

## Parked alternatives

1. Structural/perceptual preservation under a defined budget.
2. Image efficiency: comparable held-out quality with fewer training images.

Neither activates automatically after a primary no-go. Preserve negative results.

## Current phase board

| Phase | Objective | Status | Evidence |
|---|---|---|---|
| R0 | Archive history; freeze provenance/plan | COMPLETE | Active EVIDENCE_LOCK.json; archived root docs |
| R1 | Audit existing trajectories/allocation/features | PASS_TO_R2 | Active r1/FINDINGS.md and audits |
| R2 | Exact topology-history intervention | PASS, 4/4 cases | Active r2/DECISION.md |
| R3 | One deployable remedy and mechanism ablation | FULL CAMPAIGN ACTIVE; all six correctness probes PASS | Active r3/METHOD_SPEC_v1.md; campaign_v1/ |
| R4 | Locked independent-scene confirmation | Gated on R3 | At most108 final fits |
| R5 | Supported-candidate or no-go synthesis | Terminal after scientific stop | PLAN stopping rules |

Owner: master; no workers assigned. Active directory:
local_artifacts/fsgr_research/20261105_reliable_allocation_v1/.
Handoffs: local_artifacts/session_handoffs/R1-reliable-allocation.md and
R2-reliable-allocation.md. Current R3 execution handoff:
local_artifacts/session_handoffs/R3-reliable-allocation-run.md.
Read linked phase evidence rather than all history.

## New mechanism evidence

R1 accounts for all94 prior endpoints,60 trajectories/lineages, full-state and
first-forward proofs, and424 exact-target control contrasts. Native repeats
preserve camera sequences but diverge after identical starts.

R2 completed16/16 declared short native forks with no failures, repairs or extra
probes; 0.435 allocated GPU-hours under ml_at_uva/A6000, max two concurrent jobs.
Exact-history replay reduces repeated-run training-loss RMS by78.66%,74.39%,
60.98%,60.54% for t02 seeds42/43 and t04 seeds42/43 respectively. All four cases
pass the frozen50% screen; three were required. Protocol/RNG/camera/ancestry and
fixed-black-background audits pass. Plots: active r2/diagnostics/.

This supports joint allocation-history mediation in this cohort. It does not
establish a new deployable method, image-quality/DreamSim improvement, true geometry,
or broad generalization. Replay changes execution paths and jointly controls
identities/counts/order/split RNG. Two campus captures are not independent sites.

R3 rule/spec frozen: active r3/METHOD_SPEC_v1.md and METHOD_SETTINGS_v1.json.
Candidate: accept a whole native clone/split/prune batch only if its measured
RGB displacement is <=25% of current L1 error on each of two fitting views.
Unbounded ablation runs the same transaction/previews without rejecting batches.
Eight CPU checks and all six GPU correctness probes pass. Exact native preview
RGB parity (zero difference), full-state/first-forward parity and native-operation/
forced-rollback equality are verified. Frozen campaign: active r3/campaign_v1/.
Thirty final fits released in arrays22527416(t02)/22527417(t04), global collector
22527418. At most two A6000 jobs; no further correctness-probe capacity remains.
Next: monitor all30, audit their fixed quality/cost/ablation gates, then R4 design
on PASS or terminal R5 on scientific non-pass. Quality results are pending. Related-work overlaps are
recorded in active RELATED_WORK*.md. No research jobs remain running or pending
at R2 completion; inspect scheduler before new submission. Native means actual
SplatfactoModel; guidance-disabled FSGR is a separate control.

## Prior evidence and other work

AUTH-94:94/94 final30k fits and all five collectors completed. Authoritative:
local_artifacts/fsgr_research/20261101_component_attribution_v1/
NEW_ATTRIBUTION_RESULTS.json and.md. Completion/hash audit and held-out averages:
local_artifacts/fsgr_research/20261105_94fit_completion_audit_v1/.
Do not rerun these. Shifted quota's1.45% aggregate held-out gain is capture-dependent;
feature-only's t02 average gain is1.40%, with mixed native/disabled comparisons.
Full FSGR does not consistently beat native. Historical negatives remain unchanged.

The2November explorer/portable ZIP is an immutable90-fit snapshot, not final94:
local_artifacts/fsgr_research/20261102_all_experiments_explorer_v1/index.html;
local_artifacts/downloads/fsgr_experiment_explorer_20261102.zip (3.81GB).
Older human ratings do not rate current outputs. Paper1 remains separate/paused:
216/216 canonical fits; github/jhapl-nerf/papers/paper1/README.md and RESEARCH_STATUS.md.
Authors remain pending; external submission is not authorized.

Previous root docs and historical SSAS blueprint are archived at
local_artifacts/project_state/20261105_before_reliable_allocation_v1/.

R3 canary arrays22527167/22527168 and global verifier22527169 completed.
Thirty final fits and the collector are now released; do not duplicate them.
