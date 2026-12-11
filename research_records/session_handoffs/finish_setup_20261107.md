# B1 setup-identity and calibration candidate handoff

Owner: `/root/finish_setup`; date 7 November 2026; status: CPU synthetic checks
passed, 48-row updated config audit prepared and not submitted. No GPU work,
scientific fit, evaluation, or release.

Copied unfinished setup-identity v1 into
`local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b2_v7_pure_setup_identity_repair_20261107_v2/`,
updated its two provider source paths, repaired the synthetic fake-provider
factory name and generated 48 new draft contracts from the previously audited
24 configurations. The draft creates no scientific output directories. Source
and contract hash lists verify; prior candidates were preserved.

Two direct login-node unittest attempts stalled during package import and were
interrupted (exit 130); neither reached tests, both processes exited. Prepared
`b1_setup_calibration_cpu_audit_20261107_v2/` for CPU Slurm instead. Master
submitted job 22631907; independent review confirms COMPLETED 0:0, both suite
logs end OK, the result hash matches master receipt and all 138 pinned candidate
files still match. Scope is synthetic CPU, including actual `Trainer.setup`
method on a fake CPU trainer/pipeline and temporary checkpoint. It establishes
no actual trainer/data/GPU parity.

Since 22631907's 48-contract fixture mocked full serialization, and the prior
22625781 matrix used an older source version, prepared but did not submit
`b1_b2_setup_identity_config_cpu_audit_20261107_v1/`: 24 guarded constructors
and 48 repeat-specific comparisons using the setup v2 source and test-only
authority. Source/contract/package checksums, shell syntax and Python compile
pass. Runtime fixture tests are included in its Slurm script, not rerun on the
login node after the stalls. It must pass and be reviewed; a PASS would remain
CPU configuration evidence, not a B1 decision.

Other B1 gaps remain complete B2/B3 source/runtime/data and metric locks,
actual runnable scoring/calibration integration, source-version alignment,
row/analysis/tolerance freeze and master decision. Real renderer, checkpoint
restore, teacher, gradients, memory and timing are post-B1 correctness work;
external-scene detailed data checks are deferred to the amended pre-B4 gate.
The calibration v2 suite passing uses synthetic fixtures, not a real trainer,
two-capture provider or live teacher. No job submitted by this worker.
