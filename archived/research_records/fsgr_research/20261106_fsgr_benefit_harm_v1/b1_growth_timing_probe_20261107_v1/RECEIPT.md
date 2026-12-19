# B2 growth-callback correctness/timing candidate

Owner: trainer integration worker. Date: 2026-11-07. Status: NOT_RELEASED.

This separate candidate starts from the pinned, fully verified common native
step-1000 prefix and, if later released, runs exactly steps 1001–1100 for the
draft t02/seed42/C10 map-off row. It first checks the **actual runtime strategy
schedule** has exactly one eligible native growth callback in that interval,
at 1100. The callback witness records pre-growth population, duplicate/split
parent counts and post-growth/pre-prune population. A callback with zero
selected parents is recorded as such; it is not evidence that the population
grew and never triggers a retry or alternate setting.

The candidate retains the complete prefix verifier, source/input locks,
fitting-only teacher, camera/cache binding, C10 route and external map-off 5M
resource guard. It observes first-step gradient/ADC correctness, verifies one
live matched-GT and one rendered teacher forward per training step, and records
100 per-step durations and post-callback populations. Durable exclusive
timing/resource logs preserve completed steps and failure/abort records.
It records setup/restore times and GPU allocated/reserved baseline and peaks;
failure receipts attempt to record available GPU memory information. It does
not score views, save quality metrics, select checkpoints or save a scientific
fit. Existing allocation/watchdog controls apply to the **whole allocation**.

Per-step timings include synchronizations and guards but exclude their
subsequent durable log writes; total continuation time includes those writes.
First-step full-state/gradient diagnostics can hash/copy the live teacher and
other large tensors, so both step and total timings are instrumented. They are
not a full-fit time prediction, and an early t02 continuation says little about
later population scaling or t04 cost. Slurm terminal allocation accounting,
not the internal stopwatch, charges initialization, hashing, failures, teardown
and any other allocated GPU time.

`SPEC_DRAFT.json` fixes the proposed row and 100-step interval but is explicitly
unfrozen, has null source/input hashes and null per-task time reservation, and
cannot release anything. The timing task has its own B2C_TIMING ID, distinct
from scientific-fit IDs. It would count as one of the existing maximum eight
B2 correctness probes and share the existing **four GPU-hour correctness
allowance** with all other probes, calibration, preparation and failures; it
does not increase that budget. The master must include all prior charges and
every reservation in the frozen common manifest.

Ten CPU fake-only tests passed: schedule/incorrect-event refusals; zero-parent
handling; selected-parent population arithmetic; per-step feature-call count
refusal; retained partial timing events after failure; source/signature and
default-deny checks; separate timing IDs; and the shared four-hour budget gate.
They did not run a real trainer, teacher, GPU, native growth callback or model
fit. Source drafts v1–v3 are preserved; v4 matches the current 21 local source
files. The provider/probe readiness flags are False and launcher authority is
unset. Historical watchdog failure and isolated-constructor import failure
receipts are copied unchanged.

Before any real run: complete the master B1 gate and frozen source/input/
catalog/config/analysis locks; verify actual restored state, fitting-view and
teacher identity; review the first-step controls and exact growth schedule;
reserve and account the shared correctness budget; verify A6000, actual Slurm
array throttle/global two-GPU limit, scheduler/cgroup behavior and output paths;
and issue a new reviewed correctness-only source/spec/authority release. Real
N/Z and all route comparisons remain required before scientific B2 release.
No GPU job, quality metric, scientific fit or Slurm job was submitted here.
