# B1 trainer integration receipt

Owner: trainer_integration worker. Date: 2026-11-07. Status: CANDIDATE_ONLY.

Created `integration.py`, copies of the existing route and teacher guard, a CPU
mock test using the installed Nerfstudio callback type, and a CPU-only legacy
paused TrainerConfig constructor probe. Four mock tests pass. The legacy
constructor probe passes for t02/seed42/F with source manifest
`75bb0c10578ca92a133ccffb0763aa8adc9956739aaa84c8c7474cc8d0022b88`, and
reports `mixed_precision=false`, `use_grad_scaler=false` and matched-GT target.
It does not run `Trainer.setup`, perform a real restore or implement a B2 row.
The legacy task has no authority under the new plan.

The actual installed trainer computes captured gradients and ordinary backward,
performs `optimizer_scaler_step_some`, then `grad_scaler.update`, then invokes
AFTER_TRAIN_ITERATION callbacks. The adapter aborts on changed scale before ADC,
which can falsely abort on scaler growth and correctly fails closed on overflow,
but it occurs after a possible optimizer step; affected trainers must be
discarded. The observed constructor recipe disables both mixed precision and
the scaler; installed trainer sets its scaler enabled flag to their logical OR,
so a disabled scaler should retain scale 1. This is not a runtime/restored-state
check, nor a verification of all source/config identities. No precision change
was made. The failure path and cleanup were tested with a mock changing scaler.

Blockers: no real B2 config or setup path; no verified whole-runtime source and
input locks; no actual restore/first image/photometric loss check; no live VGGT
teacher identity, camera, tokens, data split or guide binding; no actual
renderer gradient, absgrad, visible mask, all-loss contribution, parameter
gradient or callback parity; no GPU timing and resource feasibility decision.
The caller-supplied restore receipt and expected class are not proof. Actual
native N and wrapper Z need separate controls. Context cleanup restores Python
method bindings but does not undo a partially completed optimizer step.

No scientific fit, training, GPU execution, Slurm submission, or release was
performed. Next: master audit candidate, prepare B2-specific config and source
locks, then use the established B1 and correctness gates.
