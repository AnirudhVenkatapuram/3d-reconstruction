# Baseline diagnostic findings

The native/disabled loss and gradient parity probe passed on NVIDIA RTX A6000 (Slurm22102535). This tests immediate computation at matched state; the cause of the seed42 full-training discrepancy remains unestablished.

Protocol: same initial seed42 Gaussian state; restored Python, NumPy, CPU Torch and CUDA Torch RNG; five actual training-sampler cameras (043,042,092,010,066); renderer/loss steps0,600,3000; each compared against an independent native/native backward repeat. No validation or reporting-test views were scored.

| Quantity | Native/native max absolute difference | Native/disabled max absolute difference |
| --- | ---: | ---: |
| outputs | 0 | 0 |
| losses | 0 | 0 |
| gradients | 2.60188244283e-08 | 3.07336449623e-08 |
| means2d_grad | 1.81898940355e-12 | 2.50111042988e-12 |
| means2d_absgrad | 1.72803993337e-11 | 2.36468622461e-11 |

All native loss terms and output tensors were bit-identical in both comparisons. Gaussian quaternions have nearly zero gradients at isotropic initialization (minimum reference L2 3.59e-10), so their relative error is not a useful magnitude test; the full JSON retains absolute, relative, and reference norms. The diagnostic acceptance rule was max absolute difference <=max(4*native-repeat difference,1e-7), with finite checks.

Source inspection of the frozen FSGR implementation: disabled get_outputs calls native and removes an absent saliency_map; feature-cache lookup is inactive; get_loss_dict delegates directly to native; get_training_callbacks adds only dataset index-to-stem bookkeeping; lambda0/max0 retains the native strategy; step_post_backward skips feature gradient clearing and delegates directly to native. A recording strategy callback confirmed both dispatch paths receive the same parameter, optimizer, strategy-state and rasterizer-info identities and preserve the same gradients. It does not execute refinement twice.

The local test does not follow learned parameter trajectories or identify the source of the 30k difference. The full seed43/44 paired trials are intended to measure repeat behavior without quality stopping.

Submitted full cohort22102536: eight native/disabled ×reconstruction/heldout ×true initial seeds43/44 runs, concurrency2,30k iterations,50k initialization, fixed WRIVA cameras, black background, native ADC, identical1000-step checkpoint cadence, symmetric native5M final-population resource abort. Every training step logs loss, all component losses, camera index, and Gaussian count; existing finite/gradient audits are retained.

Collectors22102537 and22102550 run afterany, preserve missing/failures, restrict scoring to all five validation images, use pinned DreamSim source in the recovery environment, compare seed42 validation results, and locate the first paired camera/loss/count divergence.

Artifacts: PLAN.json/source hashes; cases/*/spec.json; inputs/effective_manifest.json; inputs/*_initialization.json; PARITY_PROBE.json; execution.json; trace_collection_execution.json.

Same-device trajectory control22102720 completed three sequential601-step runs on udc-an40-29. NativeA/nativeB/disabled initial-state audits were identical, and camera order was identical. NativeA/nativeB first training-loss difference occurred atstep1 (0.30293771624565125 vs0.30293774604797363). At ADC600 nativeA split28538, nativeB28539; final post-cull populations44475 vs44449. Disabled split28539 and ended44479. Thus first-ADC trajectory divergence occurs even for implementation-identical native trainings on the same GPU. This is direct evidence of numerical sensitivity before refinement; it does not attribute the seed42 30k validation discrepancy. Full details are in same_device_native_repeat_control/NATIVE_REPEAT_CONTROL.json.

The initial seed43 reconstruction full native/disabled pair also has exactly equal initial-state audits and matching training camera order. Its first loss difference is atstep1 (0.302937775850296 vs0.3029378056526184), and first Gaussian count difference appears attrace step601 (44485 vs44463). Both were finite through approximately15k steps when checked; full validation outcomes remain pending.
