# Research goals and current state

> **Current resumption, 6 November 2026:** The user reopened U1 and requested
> completion of the remaining checks, starting with novelty. The updated novelty
> audit finds the broad claim too close to prior work; a narrow same-state,
> typed-parent claim remains plausible but not cleared. Continue U1 in order. The
> earlier U1/U6 gap decision is historical; U2–U5 remain NOT_RELEASED. See
> `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/U1_RESUMPTION_20261106.md`.

> **Terminal synthesis, 6 November 2026:** U1 closed with an infrastructure/data
> gap and U6 completed a CPU-only terminal gap report at
> `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u6/20261106_u1_gap_v2/`.
> The six
> confirmation datasets are now acquired, correcting the older bounded-search
> inventory. Camera/exposure locks, comparator source pins and the U3 event/tape
> intervention remain incomplete. No scientific fit or GPU correctness probe
> was submitted. U2–U5 remain NOT_RELEASED. Follow the current
> `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/U1_DECISION.md`;
> old draft specs and receipts are not release authority.

> **User stop, 6 November 2026:** Work stopped by request. U1 remains incomplete; U2–U6 are not released, with no scientific fit or GPU correctness probe submitted. At the last queue check only unrelated interactive job `22555148` was running and was left untouched. See `local_artifacts/session_handoffs/U1-audit.md` and `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/continuation_20261106/STATUS.md` before any resumed work.

> **Latest discovery preparation:** CPU jobs `22559162` and `22560181` completed draft discovery locks and validation-image hashes. The U2 candidate remains hard-stopped, and the latest correctness/lineage work uses CPU-only synthetic tests; no GPU probes or scientific fits have run. U1 is IN_PROGRESS; prior historical gap and design snapshots remain preserved.

> **Current U1 state:** Resumed CPU audit and implementation preparation are in progress. All six planned scenes are acquired with provisional split/loader and camera-scaling receipts. U2 and U3 control/worker candidates have CPU tests but are not frozen or released. No scientific fits or GPU probes have run; the one U1 infrastructure recovery was used for a failed mask-audit prototype. Current evidence and remaining gates: `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/continuation_20261106/STATUS.md`. Recheck live Slurm before submission.

> **Latest U1 update:** CPU acquisition `22555162`, inventory `22555169`, split assessment `22555193`, loader metadata audit `22555260`, and dimension audit `22555279` completed successfully as jobs; the latter identified uncorrected camera/image dimension mismatch for train and truck. Candidate splits remain provisional. CPU mask-loader check `22555280` was running at last observation. U2–U5 remain NOT_RELEASED; no scientific or GPU jobs submitted. See U1 worker receipts for current state.

> **U1 resumed, 6 November 2026:** Following restored scheduler access and the user’s instruction to proceed, data acquisition and remaining audits are underway. CPU acquisition job `22555162` is running under `ml_at_uva`; no scientific fits or GPU probes have been submitted. Previous U1/U6 gap records remain historical. U2–U5 remain NOT_RELEASED pending U1 requirements and written decisions.

> **Scheduler retry:** CPU test job 22554298 completed successfully on `standard-rivanna` under `ml_at_uva`. Scheduler access is restored; U1 data, source and novelty gaps remain, and U2 is not released. See `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/scheduler_recheck_20261106/RECEIPT.md`.

> **Execution update, 6 November 2026:** U1 ended in `INFRASTRUCTURE_OR_DATA_GAP`; U2–U5 were not released. Scheduler queries were denied and prospective confirmation data were not verified. U6 CPU-only gap synthesis is complete at `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u6/20261106_u1_gap_v1/`. No job was submitted in this attempt; live scheduler inventory is unknown. See `local_artifacts/session_handoffs/U1-audit.md` for remaining prerequisites. The initial design and historical board below are preserved as written, not current release status.

Updated 6 November 2026. Master: original project conversation. Read AGENTS.md
and PLAN.md. **Current focus: understanding-centered Paper 2; U0 literature and
bounded master plan complete; U1 READY. Previous method cycle remains NO_GO.**
The main-conference publication objective remains unmet.

## Objective: explain information, allocation and held-out consequences

The user selected explanation of how guidance changes allocation, quality and
held-out failure risk as the primary direction, ahead of structure-preservation
and sparse-view methods. A new winning method is optional; a novel, controlled
and generalizable scientific finding is required. This is not publication readiness.

Primary question: when does guidance add useful scene information, versus change
an adaptive allocation trajectory? Separate feature-to-parameter updates,
feature-to-density statistics, growth-parent identities/history and population;
measure held-out mean, difficult views and repeat sensitivity. Stable can still
be wrong. Training-loss divergence is not held-out quality or geometry.

U0 COMPLETE: github/jhapl-nerf/papers/paper2/
UNDERSTANDING_LITERATURE_REVIEW_20261106.md. CoR-GS already relates stochastic
densification/disagreement/error; generic variability is insufficient novelty.
U1 must audit the closest implementations and identify a specific new claim.

Enough for the broad-paper candidate: one nonredundant explanation distinguished
by a valid causal intervention and relevant nuisance/count/null controls;
independent held-out confirmation or tightly bounded absence of an expected
effect; strong initialization and second-implementation evidence; a practical
diagnostic/boundary/evaluation lesson; all uncertainty, negatives and costs
accounted for. No new winning method, human-preference or geometry claim is
required. PLAN gives exact evidence criteria; acceptance is never guaranteed.

## Active phase board and next action

| Phase | Work | Status / done criterion |
|---|---|---|
| U0 | Primary-source literature and direction comparison | COMPLETE; review/source hashes preserved |
| U1 | Novelty/source/data audit; frozen child specs | IN_PROGRESS after user reopened it; novelty narrowed, remaining data/control/implementation checks pending |
| U2 | Native/wrapper/sham/feature/routed/aligned/shifted/interaction | NOT_RELEASED;64 fits, all controls/repeats accounted for |
| U3 | Replay ×feature cross and equal-count event interventions | NOT_RELEASED;32 fits +40 short forks, held-out causal evidence |
| U4 | Locked independent-scene confirmation | NOT_RELEASED;144 fits, one frozen primary claim, uncertainty/equivalence gates |
| U5 | Second implementation transfer | NOT_RELEASED;60 fits, stated scope supported or narrowed |
| U6 | Reproducible synthesis, manuscript or explicit gap report | COMPLETE: INFRASTRUCTURE_OR_DATA_GAP; see `u6/20261106_u1_gap_v2/` |

Design base: local_artifacts/fsgr_research/20261106_understanding_allocation_v1/.
Read root PLAN.md for matrices, evidence gates, Slurm DAG and stopping rules;
PLAN_DESIGN_v1.md at the design base preserves this initial master design.
Current handoff: local_artifacts/session_handoffs/U-plan-design.md.
The current request creates the plan; zero new jobs are submitted. Later execution
can advance sequentially through passing gates without repeated routine approval.
At most300 full fits,40 short scientific forks and24 correctness probes,330 total
GPU-hours if every gate opens; costs include preparation/evaluation/recovery.
Planning ceilings do not release all work, imply statistical power or reopen old
budgets. No unplanned sweep/extra scene/seed is authorized by unused allowance.

Use ml_at_uva, actual A6000 and at most2 concurrent project GPU jobs globally.
Keep manifest/task/accounting receipts; CPU Slurm performs bulk preparation,
collection and audit. Freeze one claim before independent confirmation; mean
DreamSim primary, tail/PSNR/SSIM/LPIPS/costs retained. Six scenes are a bounded
screen, not universal evidence; views are not independent replicates. No renderer
training or teacher context on held-out targets. Root docs are preserved separately.

Terminal states: SUPPORTED_EXPLANATION, SCOPED_FINDING, NO_NEW_EXPLANATION,
INCONCLUSIVE_PRECISION, INFRASTRUCTURE_OR_DATA_GAP. A scientific non-win can still
be informative; an unexplained or imprecise result cannot be declared enough.
Stop after synthesis or a closed gate/cap; do not activate method alternatives.
The previous R0–R5 record below remains preserved and closed.

## Closed method cycle: objective and stopping decision

The cycle sought a reproducible allocation mechanism and one deployable remedy,
with independent confirmation only after the remedy passed. R2 supported the
joint-history mechanism; the frozen JRTG remedy failed R3's quality and ablation
gates. Per PLAN, R4 was not entered and R5 completed the negative evidence package.
No new method, threshold sweep, extra fits or parked direction activates
implicitly. Next eligible action is a new master/design decision.

## Closed method cycle phase board

| Phase | Objective | Final state | Evidence |
|---|---|---|---|
| R0 | Archive history; freeze provenance/plan | COMPLETE | Active EVIDENCE_LOCK.json |
| R1 | Existing trajectory/allocation/feature audit | PASS_TO_R2 | Active r1/FINDINGS.md |
| R2 | Exact topology-history intervention | PASS, 4/4 cases | Active r2/DECISION.md |
| R3 | One deployable remedy and ablation | SCIENTIFIC FAIL; 30/30 valid fits | Active r3/campaign_v1/RESULTS.json; R5 audit |
| R4 | Independent-scene confirmation | NOT RUN: entry gate failed | PLAN stopping rule |
| R5 | Terminal claim/evidence package and outline | COMPLETE, NO_GO | Active r5/20261106_terminal_v1/TERMINAL_DECISION.json |

Closed-cycle base: local_artifacts/fsgr_research/20261105_reliable_allocation_v1/.
Closed-cycle handoff: local_artifacts/session_handoffs/R5-reliable-allocation-closure.md.
No scientific or bookkeeping jobs remain active. Do not resubmit completed tasks.

## Final results and interpretation

R3 compares actual native Splatfacto, native-repeat, joint gate, gate-repeat and
unbounded control across t02/t04 and seeds 42/43/44. All 30 fits completed;
eight CPU checks and six GPU correctness probes passed. Full-state/first RGB/loss,
source/input/output identities and camera/ancestry checks pass. No recovery,
quality rerun, test fitting or reporting-test scoring was performed.

Repeat-averaged, equal-weight six-case means:

| Endpoint | Native | Joint gate | Unbounded |
|---|---:|---:|---:|
| Worst-20%-view DreamSim, lower better | 0.565993 | 0.591064 | 0.564659 |
| Whole mean DreamSim, lower better | 0.344512 | 0.458602 | 0.348916 |
| PSNR, higher better | 14.5793 | 15.4227 | 14.6473 |
| SSIM, higher better | 0.405827 | 0.454124 | 0.406432 |
| LPIPS, lower better | 0.590312 | 0.684381 | 0.588954 |

Gate tail worsens 4.43%; whole mean worsens 33.12%. Only 3/6 case tails improve,
and both capture means worsen. Removing the gate does not weaken an overall
perceptual benefit. PSNR/SSIM improvements and individual image wins are retained.

All six t02 gate runs reject every one of 131 batches, leaving about 80–81k
Gaussians. T04 acceptance counts are 92/2/1/2/1/0 of 123, showing repeat sensitivity.
Lower final population and faster fitting do not satisfy the joint quality/cost
gate. The frozen all-or-none recipe is rejected; this does not disprove every
reliable-allocation method or predict success from another threshold.

R2's positive result remains: exact joint history replay reduced repeated-run
training-loss RMS by 61–79% in 4/4 cases. It jointly controls identities/counts/
order/split RNG and changes execution paths; it is an oracle diagnostic, not a
quality-improving deployable method or variance-explained statistic. Two captures
of the same campus are not independent sites. Geometry and human-preference
improvements remain unestablished.

R3 cost: 5.554 allocated GPU-hours, including six probes, 30 fits and evaluation;
R2 cost: 0.435 GPU-hours. Maximum concurrency two actual A6000 GPUs, ml_at_uva.
R5 only performed CPU audit/report work. Unused R4 budget is not authorization
for new settings or a replacement method.

## Final report and reproducibility

Open active r5/20261106_terminal_v1/index.html offline. The folder includes all
300 predictions, 20 ground truths, six contact sheets, scientific plots, all-run/
per-view CSVs, source/spec copies, a claim/evidence matrix, protocol, labeled AI
visual observations and a manuscript outline/readiness decision. No current human
ratings were collected. The separate audit verifies 600 PNG hashes, 300 canonical
GT images, 30 checkpoint hashes and 869,970 trace rows. Original data stay immutable.

Current manuscript note: github/jhapl-nerf/papers/paper2/
RELIABLE_ALLOCATION_OUTCOME_20261106.md. The historical working draft is retained;
no full positive method manuscript or external submission is justified by this cycle.
Authors remain pending. Root snapshots are preserved before/after R5 closure.

## Parked alternatives and prior work

Structural/perceptual preservation and image efficiency remain potential
alternatives, requiring a new design decision. Neither has been activated.

AUTH-94 is complete and unchanged: local_artifacts/fsgr_research/
20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.json and.md.
Completion/held-out means: 20261105_94fit_completion_audit_v1/. Historical average
gains are mixed across seeds/captures; they are not redefined by the R3 endpoint.
R1 audits all 94 endpoints, 60 growth trajectories/lineages and 424 control contrasts.
The 2 November explorer/ZIP is a preserved 90-fit snapshot, not final 94.
Paper 1 remains separate and paused: 216/216 canonical fits; start at its README.
Previous root instructions/SSAS blueprint: local_artifacts/project_state/
20261105_before_reliable_allocation_v1/.
