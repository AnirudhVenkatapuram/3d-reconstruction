# Corrected one-step B2 feature-route candidate v2

Owner: trainer integration worker; 2026-11-07. Status: NOT_RELEASED.

The frozen v1 `probe.py` called `Trainer.train_iteration` without setting
`trainer.step` to 1001. It was never run on GPU or data; preserve v1 unchanged.
This v2 inserts `native_step.run_one`: set trainer.step, hold train_lock, call
pipeline.train, run BEFORE callbacks, verify model.step, execute the native
iteration inside the first-step gradient observer, then run AFTER callbacks.
It remains a bounded correctness probe, not full Trainer.train equivalence:
viewer/writer and automatic scoring are intentionally omitted.

Eight CPU tests passed for native order/failure checks and source/wiring gates.
V1's separate 43-test CPU suite and actual isolated config constructor receipt
remain historical evidence; they were not rerun as a full suite for this copy.
The exact v2 local sources are in `SOURCE_LOCK_DRAFT_v1.json`; external runtime,
data, checkpoint and teacher sources require master locking. Provider/probe
readiness remain False and launcher authority unset. Native/wrapper, actual
restore/teacher/gradient/GPU checks and timing remain outstanding. No job, GPU,
actual Trainer.setup, scientific fit or quality metric was produced here.
