# Restored CPU integration fixture

Owner: trainer integration worker; 2026-11-07. Status: SYNTHETIC_ONLY.

`cpu_harness.py` is executable with `CUDA_VISIBLE_DEVICES=''`. It verifies the
frozen combined snapshot manifest, pinned historical `real_prefix_restore.py`,
and installed Nerfstudio `trainer.py` hashes before using them. For each of
C00/C10/C01/C11 it builds a synthetic prefix/sidecar and CPU trainer fixture,
calls the actual historical `make_real_prefix_verifier`, then installs the
candidate resource/teacher/route scopes and calls the actual installed
`Trainer.train_iteration` and actual gsplat `DefaultStrategy` callbacks at
step 1001. The four-arm CPU comparison passed 30 same-state parameter-gradient,
capture, radii and consumed-ADC checks. The synthetic scaler and optimizer do
not reproduce actual GPU optimizer state or update behavior.

Three CPU tests passed: four-arm comparison, rejection of a tampered synthetic
sidecar and rejection without explicitly hidden CUDA. The first CPU fixture
attempt failed because the fake model used positional rather than actual
Splatfacto keyword arguments at the strategy callback; this is preserved in
`CPU_FAILURE_01.md`. The fixture was corrected to match the observed actual
keyword call, and subsequent tests passed. Synthetic losses, teachers, images,
rasterizer, optimizer and checkpoint are not real data or scientific outcomes.

This is a runnable **test fixture**, not a released actual provider. The earlier
`b1_combined_startup_20261107_v1/provider.py` contains a concrete, blocked
actual Trainer.setup / pinned initialization / historical verifier candidate;
its caller is the separately blocked `probe.py`. No missing provider call is
licensed by the CPU fixture. Real setup, model/optimizer state restoration,
teacher/guide/camera identity, actual CUDA rasterizer and timing remain unseen.
The legacy verifier's historical first-forward loss hash covers the whole loss
dictionary; the standalone photometric digest is newly observed, not a prior
independent reference.

There is no single remaining small action that establishes B1 PASS. Under
`PLAN.md`, B1 also needs final source and runtime locks, actual guide coverage
and teacher input hashes/exposure, six-scene data/camera/mask/exposure locks,
complete frozen B2/B3 specs plus provisional B4/B5 specs, row-level identities,
analysis/contrast and tolerance locks, and a written B1 decision. The smallest
useful next CPU action for this provider is to bind and verify every t02/t04
fitting-view camera/stem to a token-bearing guide and the pinned live teacher,
then include exact source/input hashes and failure rules in the B2 spec. This
must be combined with the other independent B1 requirements before a PASS.
After B1 PASS, a separately gated real GPU correctness and timing test remains
necessary; CPU receipts do not establish parity or feasibility.

No actual trainer setup, Slurm job, GPU execution, scientific fit or phase
release occurred.
