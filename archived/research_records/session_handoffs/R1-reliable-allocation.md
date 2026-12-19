# R1 reliable allocation handoff

Owner: master/root. Date: 5 November 2026. Status: PASS_TO_R2.

R0 archives are at local_artifacts/project_state/20261105_before_reliable_allocation_v1/.
Active stage: local_artifacts/fsgr_research/20261105_reliable_allocation_v1/.
Read root AGENTS.md, GOALS.md, PLAN.md, then r1/FINDINGS.md.

Completed: all94 endpoints; all60 full growth traces and final ancestry; 424
exact-target-matched control contrasts (including disclosed discovery references);
all60 state/first-forward checks; hashes of six original checkpoint/sidecar pairs;
source routing and callback alignment. R1 is read-only; no new metric scoring.
Outputs: r1/RESULTS.json, STATE_SOURCE_AUDIT.json, ALL_CONTROL_CONTRASTS.json,
FINDINGS.md, population_paths.png/.pdf. Existing outcomes stay immutable.

Native repeats preserve full camera sequences but diverge in loss within updates
1003–1006 and populations after refinement1100 (trace1101). This supports testing
history mediation; it does not prove a cause or an image-quality remedy.

R2 code: fsgr/fsgr/research/topology_replay.py and
fsgr/scripts/topology_replay_pilot.py. Frozen child sources/specs under r2/t02
and r2/t04. Exact masks/order/counts/split RNG are checked. Replay is a diagnostic
oracle. Native controls are actual SplatfactoModel; feature/attention losses off.

Next: launch recorder/first-replay jobs; release remaining forks only on correctness.
Cap16 scientific short forks plus at most2 correctness probes, total10 GPU-hours,
max2 A6000 jobs, ml_at_uva. No jobs existed at the prelaunch scheduler audit.
Scientific endpoint: loss-disagreement RMS over2001–5000, at least50% reduction
in3/4 valid cases. Failed gate ends the cycle at R5; no threshold revision.
R3 is unavailable until this gate passes plus a concrete novelty-checked design.
