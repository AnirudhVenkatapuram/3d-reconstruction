# Corrected one-step B2 native N / disabled-wrapper Z candidate v2

Owner: trainer integration worker; 2026-11-07. Status: NOT_RELEASED.

The frozen v1 `probe_nz.py` called `Trainer.train_iteration` without setting
`trainer.step` to 1001. It was never run on GPU or data; preserve v1 unchanged.
This v2 inserts `native_step.run_one`: set trainer.step, hold train_lock, call
pipeline.train, run BEFORE callbacks, verify model.step, execute the native
iteration and validate its photo loss, then run AFTER callbacks. It is a
bounded correctness probe, not full Trainer.train equivalence: viewer/writer
and automatic scoring are intentionally omitted.

Seven CPU tests passed, including synthetic N/Z historical prefix verifier,
first RGB and separate photometric scalar, actual Trainer iteration and gsplat
callback types, reference gradient/ADC checks, wrong-step refusal and release/
source checks. V1's actual pinned N and Z config-construction CPU checks remain
historical evidence; the actual constructor was not rerun for this copy. Local
sources are in `SOURCE_LOCK_DRAFT_v1.json`; all external runtime/data/checkpoint
locks, actual native/wrapper restore and GPU parity remain open. Provider/probe
readiness remain False and launcher authority unset. No job, GPU, actual
Trainer.setup, scientific fit or quality metric was produced here.
