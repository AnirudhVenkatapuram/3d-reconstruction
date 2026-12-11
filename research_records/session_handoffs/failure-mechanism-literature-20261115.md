# Failure-mechanism prior-work review

Owner: master. Date: 15 November 2026 local / 16 November UTC.
Status: literature triage complete, conditional CPU research preparation.

User requests failure-mode causal understanding and eventual removal across
VGGT, 3DGS and FSGR, beginning with known causes/remedies and novelty exclusions.
No subagents or new GPU/scientific jobs used. Existing running-job state was
not refreshed or changed; inspect Slurm before any subsequent execution.

Deliverable:
`github/jhapl-nerf/papers/paper2/FAILURE_MECHANISM_LITERATURE_20261115.md`.
Archive: `local_artifacts/fsgr_research/20261115_failure_mechanism_literature_v1/`.
43 primary-source resources archived, including preserved 6 November versions;
manifest records source hashes and provenance. Reading-depth and search records
separate targeted analysis from auxiliary/project-page leads. Review is bounded,
not proof of novelty. Artifact hashes/checks are in VALIDATION.json.

Key results: all eight historical tags have substantial known competing causes;
generic pose/initialization sensitivity, transient-growth amplification, attention
utility, opacity ambiguity, reflection limitations, calibration and background
handling are already studied. Four previously proposed questions are audited
individually. The candidate gap is a selective feature-route/extracted-growth-
policy interaction producing an independently measurable failure beyond those
known explanations. No such mechanism or remedy is established locally.

The sample TSV has 40 curated rows, using only floaters/blur/dynamic_ghost as
primary tags. It is neither balanced across eight tags nor a prevalence study.
No new image inspection, annotation, geometry assessment or outcome was made.
MEASUREMENT_CONTRACT_DRAFT.md separates symptoms, location/content, candidate
mechanism/evidence level and protocol/exposure/task. A suppression endpoint must
also assess correct-content recovery and collateral failures.

GOALS.md and PLAN.md received a scoped user-direction addendum. Their complete
pre-edit versions and AGENTS.md are archived in root_before_literature_update/.
Historical taxonomy and existing dirty implementation files were preserved.

Next eligible action: follow the existing RECONCILE/MEASURE sequence, inventory
actual saved arrays against the draft and resolve core44/attention16 source
differences before interpreting a mechanism. Write exact bounded diagnostics
only if supported; retain failed parity, all outcomes, teacher/exposure gates
and independent external restore requirements. Remedy tests need frozen claim,
known-remedy controls, endpoints, rows and runtime budget. No automatic large
matrix, extra repeat/seed, or B4 release. Main-conference objective is unmet.
