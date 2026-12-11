# Research goals and current state

Updated 6 November 2026. Master: original project conversation. Read AGENTS.md
and PLAN.md. **Current focus: understanding-centered Paper 2; U0 literature review
complete. The previous bounded method cycle remains complete: NO_GO.**
The main-conference publication objective remains unmet.

## Current master decision: understanding before another method

The user selected explanation of how guidance changes allocation, quality and
held-out failure risk as the primary direction, ahead of structure-preservation
and sparse-view methods. A new winning method is optional; a novel, controlled
and generalizable scientific finding is required. This is not publication readiness.

U0 COMPLETE: primary-source review, direction comparison, closest-overlap analysis,
candidate questions and evidence gaps are recorded in github/jhapl-nerf/papers/
paper2/UNDERSTANDING_LITERATURE_REVIEW_20261106.md. CoR-GS already relates stochastic
densification, disagreement and error. Initialization/densification interactions,
gradient failure diagnoses and beneficial exploration also have close predecessors.
The candidate question is useful guidance information versus allocation-path
perturbation, with continuous/discrete routes and held-out outcomes separated.
Novelty is provisional; the closest implementations have not been audited.

Sources: local_artifacts/fsgr_research/20261106_understanding_literature_v1/.
Handoff: local_artifacts/session_handoffs/U0-understanding-literature.md.
Scope authorized in this step: literature and design, zero new fits. No old
budget is reopened. Next eligible action is a new bounded understanding-study
design and implementation-overlap audit, not automatic experiment submission.
Both method alternatives remain parked. The R0–R5 record below is unchanged.

## Closed method cycle: objective and stopping decision

The cycle sought a reproducible allocation mechanism and one deployable remedy,
with independent confirmation only after the remedy passed. R2 supported the
joint-history mechanism; the frozen JRTG remedy failed R3's quality and ablation
gates. Per PLAN, R4 was not entered and R5 completed the negative evidence package.
No new method, threshold sweep, extra fits or parked direction activates
implicitly. Next eligible action is a new master/design decision.

## Current phase board

| Phase | Objective | Final state | Evidence |
|---|---|---|---|
| R0 | Archive history; freeze provenance/plan | COMPLETE | Active EVIDENCE_LOCK.json |
| R1 | Existing trajectory/allocation/feature audit | PASS_TO_R2 | Active r1/FINDINGS.md |
| R2 | Exact topology-history intervention | PASS, 4/4 cases | Active r2/DECISION.md |
| R3 | One deployable remedy and ablation | SCIENTIFIC FAIL; 30/30 valid fits | Active r3/campaign_v1/RESULTS.json; R5 audit |
| R4 | Independent-scene confirmation | NOT RUN: entry gate failed | PLAN stopping rule |
| R5 | Terminal claim/evidence package and outline | COMPLETE, NO_GO | Active r5/20261106_terminal_v1/TERMINAL_DECISION.json |

Active base: local_artifacts/fsgr_research/20261105_reliable_allocation_v1/.
Current handoff: local_artifacts/session_handoffs/R5-reliable-allocation-closure.md.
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
