# R2: does discrete allocation history mediate divergence?

Read root PLAN.md and DECLARATION.json before interpreting results. This pilot
is an intervention on training history, not a proposed reconstruction method.

For each of t02/t04 and seeds42/43, restore the same verified actual-native
step1000 state (parameters, optimizer, scheduler, scaler, strategy, RNG, queues
and cameras). All four arms train1001–5000 using native Splatfacto photometry.
Feature losses, weighted L1 and attention steering are disabled in every arm.

- A/record: optimize normally; save every clone/split/prune operation mask and RNG.
- B/adaptive_repeat: independent normal optimization from the same full state.
- C/replay: optimize parameters while prescribing A's exact allocation history.
- D/replay_repeat: independently repeat C from the same full state and history.

C/D keep their own continuous Gaussian parameters and optimizer evolution. They
inherit A's discrete choices, parent ordering and split random stream. Exact
count/mask/event/RNG/camera/final-ancestry checks prevent a loose count-matching
control from being mistaken for an exact topology intervention. A's future choices
are an oracle, so this cannot be deployed as a new reconstruction algorithm.

The primary comparison is training-loss RMS disagreement for C/D versus A/B over
updates2001–5000. All four cases must be valid; at least3 must show a50% reduction.
The engineering gate is frozen before outcomes. No early quality stopping,
seed replacement, DreamSim selection, test rendering or30k quality claim.

CPU correctness checks are in CPU_CHECKS.json. Per-capture execution receipts
record actual Slurm jobs and source/input hashes. The first record/replay checks
passed in both captures; the remaining forks release only on correctness.
Collectors emit RESULTS.json/.md. The secondary read-only figure/cost audit is
frozen under analysis_source/; invoke audit_topology_replay.py after valid completion.

Limits: tape recording, shadow-mask computation and replay serialization change
execution paths; RNG equality does not mean deterministic CUDA reductions. Mask
bit disagreement repeats identities across events and is not a count of unique
Gaussians. Native choices in replay phases where A had no operation are not stored.
No scene-level generalization, human judgment, true geometry or image-quality
improvement follows solely from loss-disagreement reduction in this short pilot.

Cap16 scientific forks,10 total GPU-hours including at most2 correctness probes,
max2 concurrent actual A6000 jobs under ml_at_uva. One versioned correctness
recovery permitted, none used at first replay gate. Scientific non-pass stops the
cycle at R5; a pass permits R3 design review, not automatic remedy training.
