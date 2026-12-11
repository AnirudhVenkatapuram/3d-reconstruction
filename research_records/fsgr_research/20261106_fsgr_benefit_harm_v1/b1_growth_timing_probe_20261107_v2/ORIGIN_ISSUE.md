# Preserved timing-v1 step-order issue

The earlier frozen and unrun `b1_growth_timing_probe_20261107_v1` called
`Trainer.train_iteration(trainer, step)` directly without first updating
`trainer.step`. The pinned native `Trainer.train` assigns `self.step = step`,
acquires `train_lock`, sets `pipeline.train()`, invokes BEFORE callbacks,
executes the iteration and invokes AFTER callbacks. The issue was found by
source inspection; no v1 scientific or GPU outcome exists. V1 is preserved.

This v2 explicitly mirrors that step assignment, lock, train-mode and callback
order, and refuses if the native BEFORE callback does not update `model.step`.
Viewer/writer and automatic evaluation are intentionally not invoked; v2 is a
bounded correctness/timing diagnostic, not full `Trainer.train` equivalence.
