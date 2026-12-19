# U2 correctness worker v4 — trainer sequence and donor tape

Status: REVIEW_REQUIRED, NOT_RELEASED. No U1 PASS, correctness release, job, GPU or scientific run. v3 remains unchanged. Source pin SHA-256 `ae86d26e86a11c46b37d5d8da1c282ee9931fdd1a33f00b8c6239f1d49cce04d` covers all Python and Slurm files.

The bounded 100-step and one-step correctness loops now set `trainer.step` to the current step and call `trainer.pipeline.train()` before BEFORE_TRAIN_ITERATION callbacks, matching the installed Nerfstudio Trainer.train order. The model's frozen teacher still needs to return to eval mode through its own `_maybe_load_vggt` path; a CPU mock tests this transition, not real VGGT or CUDA. The bounded loop now calls a repeat0 Z/A donor tape's `finish()` exactly once, inside the active guard scope after growth/prune validation and before scope exit. Missing or unexpected tapes fail closed. This fixes v3, which did not finalize tapes and could not pass its own scope exit. Correctness-probe donor tapes are test artifacts; they are not the U2 final-fit donors for U3.

GPU-lease accounting now requests canonical `sacct --format=JobID,State`, and phase-accounting parser documentation uses `JobID` in place of `JobIDRaw`; the independent collector must use the same format. Worker device/event receipts use canonical `<array-job-id>_<array-task-id>`, with allocated numeric `SLURM_JOB_ID` retained separately. Actual live `sacct`/device reconciliation is not tested here.

Validation: CUDA-hidden CPU targeted suite across array dispatch, probe paths, release, setup, bounded/one-step loops, GPU lease, phase accounting, teacher guard, donor integration, diagnostic/event receipt and comparison ran 53 tests and passed. The 100-step mock checks `trainer.step` and model training mode on every callback. Two donor integration tests exercise installed gsplat DefaultStrategy and frozen FeatureSteeredStrategy with real topology tape/guard operations on synthetic CPU fields and verify one grow/prune manifest before scope exit. Real full Trainer setup, actual camera/optimizer/teacher behavior, CUDA, Slurm and end-to-end collector remain untested. Earlier v3 defects and earlier test-fixture failures are preserved in previous receipts; no quality or causal result is implied.

The central array and GPU resource settings, source/manifest/owner gates, setup-failure limitation and no-auto-submit behavior remain as described in `RECEIPT_ARRAY_V3.md`. `%2` does not control non-cooperating sessions: master must check live inventory, coordinate all project GPU work and reconcile every task. Master must freeze complete U1/U2/U3 specs, sources and input/owner identities; submit only bounded correctness probes after written U1/correctness gates; and require an independent correctness decision before 64 scientific fits. The CPU suite cannot release those gates.

Exact final focused-suite command and output:

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/qzf7nj/.conda/envs/ns2/bin/python -m unittest -q test_array_contract test_probe_paths test_run_probe test_integrated_driver test_correctness_release test_setup_guard test_bounded_correctness test_correctness_loop test_gpu_lease test_phase_contract test_teacher_data_guard test_donor_loop_integration test_diagnostic_collector test_event_receipts test_event_compare
----------------------------------------------------------------------
Ran 53 tests in 2.856s

OK
```
