# U2 first-step feature-route correctness gate — v5

Status: REVIEW_REQUIRED; not frozen or released. Source pin SHA-256 `1b3f35eed81d28ed7c4509db91db030580980f80b595802a7adc5e964284bf1e`. No Slurm jobs, GPU use or scientific fits by this task. Earlier v4 snapshot remains unchanged.

The bounded worker now records the photo-only projected absolute-gradient digest from the same-forward pending route capture, the absolute-gradient digest consumed by the strategy, and raw/applied feature-gradient digests and nonzero flags. Probe results also include spec, manifest, candidate source and input-lock hashes. The old v4 receipt omitted the photo-only ADC digest and explicit raw/applied flags, so it cannot establish the intended F/R route or S-zero checks.

`collect_routes.py` is a CPU CLI accepting a master-pinned contract and querying real `sacct -X` itself with canonical `JobID`. It binds F/R/S/FA results and A6000 device receipts to distinct tasks/jobs and source/spec/manifest/input digests; checks complete supplied accounting, ml_at_uva/GPU allocations, terminal success and <=4 allocated GPU-hours; and fails closed on missing evidence, mismatched same-state digests, loss/continuous-parameter-gradient or feature-path parity, absent/zero raw feature, nonzero sham gradient, wrong ADC value, or ineffective ADC manipulation. F/FA are checked for first-step gradient/loss and photo-backward consistency. Success is `CONDITIONAL_ROUTE_CHECK_PASS`, never science, quality, or release. Bitwise hash equality is strict; legitimate GPU nondeterminism is unresolved/inconclusive, not a scientific failure. This route gate alone does not validate N/Z nuisance, shifted-map manipulation, full restore, all-seed/capture paths, U3, or overall U2 correctness.

Command after real jobs, on CPU, with a master-constructed immutable contract that includes the complete correctness/shared-GPU job inventory and hash-bound per-route `DEVICE.json`/`PROBE_RESULT.json`:

```
/home/qzf7nj/.conda/envs/ns2/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/u2_worker_array_20261106_v5/collect_routes.py --contract /ABSOLUTE/CONTRACT.json --contract-sha256 SHA256 --output /ABSOLUTE/NEW_RESULT.json
```

Contract has exactly version/phase/mode/spec_sha256/manifest_sha256/source_sha256/input_sha256/jobs/runs. Runs maps F/R/S/FA to `result_path`, `result_sha256`, `device_path`, `device_sha256`. Collector source/code identity and record hashes are checked; contract completeness and same-user file authorship are not independently proven. Any pending/failed/missing/account-mismatched job or invalid device evidence prevents a pass; preserve raw Slurm/stderr and reconcile errors separately. Shared GPU work must be included in `jobs`. Collector output is exclusive and cannot authorize release.

Validation with CUDA hidden: `python -m unittest -q test_collect_routes test_array_contract test_probe_paths test_run_probe test_integrated_driver test_correctness_release test_setup_guard test_bounded_correctness test_correctness_loop test_gpu_lease test_phase_contract test_teacher_data_guard test_donor_loop_integration test_diagnostic_collector test_event_receipts test_event_compare` produced:

```text
----------------------------------------------------------------------
Ran 59 tests in 3.120s

OK
```

Tests use synthetic receipts and mocked sacct; native/guided topology tests use installed gsplat on synthetic CPU tensors. Real Slurm invocation, A6000 identity, full Trainer setup, camera and teacher context, CUDA/autograd/AMP/scale semantics and first RGB/loss restoration are not verified. U1 decision, frozen child specs, exact input/owner/trust locks, central global-GPU coordination, correctness release and actual jobs remain outstanding. User requested no job from this task.

Final correction: collector additionally requires each result to cover steps 1001–1100 and witness the scheduled growth callback. The prior snapshot pin `8749073c533c316ac2eaa25335b53cc6dc0006152909b1dae767f414ffce0149` and its 58-test 14.627s run predate this correction and must not be treated as the final source.

Final negative-test addition verifies that an incomplete growth witness is rejected. Earlier pins `8749073c533c316ac2eaa25335b53cc6dc0006152909b1dae767f414ffce0149` and `5556229a9869881261ed3537c489368f4de46d374fe4914fd7f911e1671d59d5` predate the final test.
