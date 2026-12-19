# R3 execution handoff

Owner master/root. Date5November2026. Status FULL_CAMPAIGN_RELEASED.
Read root AGENTS.md, GOALS.md, PLAN.md, then the frozen active r3/METHOD_SPEC_v1.md.
Active base: local_artifacts/fsgr_research/20261105_reliable_allocation_v1/.
Campaign: r3/campaign_v1/; physical scratch alias resolves under WRIVA fsgr_research.

## Completed and running

Design entry passed; eight CPU tests passed. Six native/gate/unbounded seed42
canaries across t02/t04 passed, with zero native-preview RGB error. Full-state/
first-forward proofs and within-process native-operation identity/forced exact
rollback passed. No quality scoring in probes, no repairs. All6 short-probe slots
are consumed. CORRECTNESS_PASSED.json and CORRECTNESS_RELEASE_RECEIPT.json record
proof hashes. Canary arrays22527167/22527168, verifier22527169 are complete.

Thirty final fits are released:22527416(t02)/22527417(t04), tasks0–14%1 each.
Collector22527418 depends afterany on both arrays. All ml_at_uva/A6000, at most2
concurrent GPUs,1h per fit, R3 total36GPUh including canaries/evaluation.
Inspect squeue and sacct -X before acting. Do not duplicate/resubmit missing work
or treat pending dependencies as failures. Final rows require TASK_COMPLETE.json.

## Rule and interpretation

Single candidate joint refinement trust gate: snapshot native field/optimizer/
strategy/RNG, preview whole native clone/split/prune batch on two deterministic
fitting cameras, accept iff max rendered L1 displacement/current L1 error<=.25;
otherwise exact rollback. Native photometric optimizer and opacity resets retained.
No teacher/attention. The unbounded ablation performs the same previews/transaction
but commits every finite proposal. It controls execution overhead and removes
acceptance; it does not distinguish the gate from a matched smaller-capacity model.
No source or numeric change after candidate outcomes. Specs/inputs/source SHA
are in each child PLAN.json; do not edit those frozen files.

Code: fsgr/fsgr/research/joint_refinement.py,
fsgr/scripts/joint_refinement_pilot.py and tests/research/test_joint_refinement.py.
Snapshot reference semantics are valid only across pinned native topology ops,
not across optimizer steps or in-place statistics/opacity resets. Proposed native
growth journal entries are tagged proposal=true and can include rejected changes;
use joint_refinement_events and final ancestry for committed history. Do not
interpret the old-format growth journal as entirely committed in these arms.

## Exposure, costs, next gate

EXPOSURE_LEDGER.json separates fitting RGB, no teacher context, validation and
reporting-test targets, and discloses upstream WRIVA pose-provider exposure as not
newly audited. Anchors use fitting views only. This campaign is held-out, not dense
train-includes-test. Shared immutable native0–1000 prelude, then train1001–29999.
All arms are actual SplatfactoModel; disabled FSGR is not used as native baseline.
Time includes startup/state restore/previews/rollback. Common historical prelude
is disclosed separately; allocated GPU/evaluation cost is additional reporting.

Collector emits campaign_v1/RESULTS.json/.md after all30 tasks. Independently
audit completeness, target hashes, sources, raw per-view tail computation,
repeated means, costs/populations and failures. No interim quality-based stopping.
Parent/frozen spec: >=5% worst20%-view DreamSim improvement, both captures improve,
>=4/6 cases improve, whole-mean margin.005/no capture>.01, time/count<=1.10,
unbounded ablation has worse overall tail. Repeat-average first; six equal cases.

If scientific NO_GO, finish terminal R5 package and stop this cycle. If invalid/
resource failure, account for it explicitly as a gap; do not spend beyond caps.
If PASS, prepare frozen R4 dataset/baseline spec before independent confirmation;
no automatic R4 submission. Main-conference readiness is not established.
Structural preservation/image efficiency remain parked; Paper1 stays separate.
