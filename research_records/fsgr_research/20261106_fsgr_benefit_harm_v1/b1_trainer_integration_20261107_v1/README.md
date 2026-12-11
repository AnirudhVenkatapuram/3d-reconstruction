# B1 trainer integration candidate

This versioned directory composes the existing B route and fitting-only teacher
guard through `integration.installed_controls`. It requires a verified-prefix
receipt, exact expected model class and explicit scaler tolerances; it restores
original method bindings even when installation fails. No function here trains,
loads a checkpoint, submits a job or grants a phase release. The caller-supplied
receipt and model class are checks, not cryptographic proof or actual restoration.

`test_integration.py` exercises five paths with a fake model and rasterizer but
the installed `nerfstudio.engine.callbacks.TrainingCallback` class. Tests also
check refusal without a restore receipt and cleanup after partial installation.
This does not establish current trainer/teacher/rasterizer/optimizer correctness.

Required before any use: actual source and input locks; full restored optimizer,
scaler, strategy, RNG and camera state with first RGB/photometric verification;
teacher hash, matched-GT and fitting-data enforcement; live GPU gradient and
state parity; actual visibility, loss contributions, callback and timing checks;
prospective tolerances and gate decision. Native N and wrapper Z are outside this
module and require independent instrumentation.

Known open issue: the native trainer updates GradScaler after the optimizer
step and before AFTER_TRAIN_ITERATION. The copied adapter fails when the scaler
changes between capture and the callback; with dynamic scaling this can happen
on overflow or scale growth. An abort can thus occur after an optimizer step.
The affected trainer must be discarded, and any possible recovery must be
designed and separately tested. Do not weaken the fail-closed guard. The scoped
context always restores Python bindings, but does not roll back training state.

Tests: `/home/qzf7nj/.conda/envs/ns2/bin/python test_integration.py`; four passed,
including the mock scaler-change failure and hook cleanup. The separate
`cpu_prepare_legacy_constructor.py` constructs a paused, source-pinned *legacy*
trainer configuration with CUDA hidden. It is neither a B2 configuration nor a
phase release; it does not call `Trainer.setup()` or attach the B controls.
No scientific fits, GPU work, changes to frozen artifacts, or Slurm jobs.
