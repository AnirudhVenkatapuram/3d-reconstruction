# B0 handoff: FSGR benefit/harm redesign

Owner: master, single session. Date: 6 November 2026.
Status: COMPLETE, CONDITIONAL_GO_TO_FEASIBILITY. No scientific result established.

## User decision and authorization

The user selected: under what conditions does feature guidance change from
helping to harming unseen-view quality, and which training interaction causes
that change? They requested new AGENTS/GOALS/PLAN and a publication-oriented
novelty check. Those tasks are complete. Execution of new scientific jobs was
not part of this request. Work remains in one session; no subagents spawned.

## Changes and evidence

- Replaced root AGENTS.md, GOALS.md and PLAN.md with a consistent B0–B6 design.
- Archived old roots before changes, verified hashes before installation, and
  retained all U1–U6 and R0–R5 evidence. Archive location/hashes are in
  `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b0/ROOT_ARCHIVE.json`.
- Added `github/jhapl-nerf/papers/paper2/FSGR_BENEFIT_HARM_NOVELTY_20261106.md`.
  Closest reviewed works include CoR-GS, Drop-In Perceptual Optimization, FreGS,
  Perceptual-GS, AD-GS, Effective Gaussian Management, Revising Densification,
  AbsGS, initialization analysis, exploration, loss-aware ADC and HPC.
- Archived 14 primary web documents/project/reviewer pages with hashes at the
  new base's `b0/sources/`. SOURCE_MANIFEST.json records exact requested/resolved
  URLs and retrieval times. SEARCH_LOG.json records targeted queries. This was
  a targeted paper review, not an exhaustive search or new code execution audit.
- EVIDENCE_INDEX.json hashes 11 existing evidence files, all present. B0 decision
  is in b0/DECISION.json. Previous evidence supports hypotheses, not the planned
  feature-route/held-out explanation.
- PLANNED_TASKS_v1.json enumerates 300 distinct unreleased fits: 48/40/132/80 for
  B2/B3/B4/B5. Source/input/spec hashes and Slurm IDs are deliberately null.
  It is planning-only, never submission authority. Correctness probes at most 24;
  total cap 324 GPU-hours including 6 synthesis hours, inside old 330-hour envelope.

## Scientific design and interpretation

Four computation-matched arms independently apply feature gradients to
parameters and direct ADC statistics. Native, disabled-wrapper, live-graph sham,
and global-gradient-magnitude controls address important alternatives. Explicit
attention-growth off/on is the primary condition; shifted guidance is a
discovery null. Weighted RGB/dropout are off; this is not full historical FSGR.

The primary held-out quantity is the difference between feature effects under
map-on/off. The confirmatory family contains that interaction, each conditional
effect, and the route and scalar-control contrasts in the map-on condition.
Sign reversal needs independently supported benefit and harm. Fresh scene
confirmation uses strong SfM; separate panels change implementation and objective.
The alternative objective is LPIPS-Alex, with a training-only scalar calibration
formula frozen in B1 and executed under B2 correctness before scientific outputs.

Routing removes a direct feature-to-ADC path; indirect effects through changing
parameters remain. Do not claim unique mediation, fixed counts, pure parent
effects, universal scene prediction, geometry, or human preference. The first
practical output is a validated composition boundary, not a fitted predictor.

## Novelty/publication verdict

Potentially publishable in a main conference IF there is a substantial new
conditional explanation, valid selective intervention, independent held-out
support, practical consequence and adequate stated transfer. Mere inconsistent
runs, known gradient/loss-scale coupling, shifted-map ablations, or a new control
combination are insufficient. No first-use or readiness claim. B3 must re-audit
the exact discovered claim before confirmation; weak/known/noisy outcomes stop.

## Validation and scheduler

Planning ledger counts, ID uniqueness and cap arithmetic were checked. All
existing evidence links in EVIDENCE_INDEX are present. Root install verified
the pre-edit hashes against the archive to prevent concurrent overwrite.
No implementation tests, training, rendering, metric scoring or job submissions
were performed. Nested repository was already dirty; implementation left alone.

Read-only squeue/sacct -X found only unrelated interactive job 22570563 under
ml_at_uva. It was left untouched. Receipts: b0/SQUEUE.txt, b0/SACCT.txt. No
scientific dependencies are running; recheck live scheduler before submitting.

## Next eligible action and limits

On execution instruction, B1: reconcile all 94 contrasts; audit actual selective
routes and CS; pin sources/teacher/environment; finish six-scene camera/exposure
locks; freeze B2/B3 and transfer specs/analysis; issue B1 decision. Old candidates
have CPU checks but no actual-GPU correctness receipt. Train/truck scaling,
teacher provenance/guide path coverage and restore integration remain open.
No old U1/U2 release record authorizes new work. At most2 actual A6000 GPUs
globally, ml_at_uva; stop on invalid controls, exhausted caps or failed gates.
