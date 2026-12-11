# Corrected B2 growth-callback timing candidate v2

Owner: trainer integration worker. Date: 2026-11-07. Status: NOT_RELEASED.

This new snapshot preserves the v1 issue in `ORIGIN_ISSUE.md` and adds native
`trainer.step` assignment, `train_lock`, `pipeline.train()` and BEFORE → native
iteration → AFTER callback ordering for each fixed step 1001–1100. It also
requires the BEFORE callbacks to bind the matching `model.step`. Eleven
CPU-only fake/failure-rule tests passed, including the new order/refusal check;
no real trainer setup, GPU, Slurm job or scientific fit occurred.

All v1 timing constraints remain: draft t02/seed42/C10, exact actual schedule
validation, zero-selected growth reported without retry, fitting-only teacher
and route/resource guards, per-step feature counts and timings, setup/restore
and memory summaries, no quality metrics, and the shared existing 4-GPU-hour B2
correctness cap. The spec remains unfrozen with null reservation/source hashes.
Timing is instrumented and is not a full-fit prediction. Output/source locks,
actual runtime/GPU correctness and scheduler/accounting gates remain open.

Flags remain blocked and launcher authority unset. Source draft v1 covers local
runtime files only; the master must independently lock all external source,
environment, inputs, verified catalogs, checkpoint and operational authority.
