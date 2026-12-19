# U2 5M population resource safeguard candidate v1

Status: isolated CPU/source preparation; no trainer integration, frozen campaign spec, GPU work, scheduler job or release. Existing paused worker's launch and training guards remain intact. This is a resource abort, not an algorithmic point cap and not a quality-based stop.

`resource_guard.py` provides `check_population` for an initial/iteration-boundary check and a scoped wrapper for `gsplat.strategy.ops` and `gsplat.strategy.default` duplicate/split/remove aliases. It checks task/step and aligned boolean mask, computes the projected population before mutation, and refuses a duplicate/split if it would exceed 5,000,000. Exactly 5,000,000 is permitted. It verifies after each call that the actual population matches the inspected backend's 1→2 split/duplicate/remove arithmetic and refuses unexpected module aliasing or nested guards. `ResourceAbort` carries the phase/task/step/operation/counts and explicit `algorithmic_point_cap=false`.

`lifecycle.py:abort_marker_sink` can atomically create one `RESOURCE_ABORT.json` under an externally hash-pinned task owner directory with task and Slurm ID, retaining the counts and flagging `requires_sacct_reconciliation=true`; it does not claim a terminal scheduler state or overwrite existing markers. If marker creation fails, the failure propagates rather than declaring a complete receipt. Actual lifecycle integration, Slurm ID/environment checks and reconciliation remain unimplemented.

Five CPU tests pass with CUDA hidden. Four use synthetic module/owner fixtures to check exactly-at-limit, pre-op above-limit, preexisting >5M, invalid masks, aliases/nesting/restoration, no-overwrite marker and bad owner. One invokes the installed gsplat `duplicate` through the real `default` and `ops` aliases on CPU and checks population, ancestry and optimizer parameter identity. Command:

```bash
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/u2_resource_guard_v1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/qzf7nj/.conda/envs/ns2/bin/python -m unittest -v test_resource_guard
```

## Limits and required review before any future wiring

- This wrapper is not installed in the paused campaign. A future frozen worker must call `check_population` at the initial state and every iteration, hold the guard around all allowed topology operations, verify the pinned backend and operation ordering, and use source-checked wrapper composition with the U2 A-donor topology recorder. The current alias identity guard will reject competing recorder wrappers rather than silently bypass them; their correct scoped composition remains unimplemented. Other methods that mutate population without these three aliases are not covered.
- Actual Splatfacto density callbacks run AFTER `train_iteration`: optimizer/scaler/scheduler work has already occurred when a proposed growth operation is blocked. The updated in-memory state must be marked invalid/resource-aborted and retained for accounting, not treated as an unmodified checkpoint or valid endpoint. No partial success or quality-based retry is permitted.
- The 5M population bound does not prevent intermediate CUDA allocations, teacher memory, renderer buffers or optimizer copies from failing below 5M. Such failures need their own resource/infra classification, accounting and evidence; never infer the guard guarantees memory safety. It is not a forced population target.
- The arithmetic matches only the inspected installed gsplat `split` implementation, which emits two children. Installed `ops.py` SHA-256 `dd2d9b1c8ba5993115d23cc8d5e43153d03c4dcb5979297e2015eaae81b4828b`; `default.py` SHA-256 `21e28f5c3782765a73388e5867078c0fc4f02f7f8eafd87c714f4535df8d8c63`. The scope does not itself check those file hashes; the eventual worker must verify/freeze them and fail on backend or semantics changes. Actual CUDA/state/optimizer/RNG behavior remains untested.
- Synthetic owner and Slurm IDs in tests are not scheduler evidence. A real CPU collector must bind the no-overwrite marker to actual Slurm accounting, task/source/input IDs and GPU/cost records. Missing marker, scheduler failure or interrupted write is an explicit gap, not a passing or favorable result. No automatic rerun or cancellation is authorized by this candidate.

Candidate SHA-256: `resource_guard.py` `f33745f8e881cf1da6bb26c3d76a26764f3053505ae1a032ef781c192b24cc3a`; `lifecycle.py` `3a8de1a9119b2868591ad53955f36329bf292dadf11646fff54b38a298f48f24`; `test_resource_guard.py` `9f283ff9cc78cdf7d9f8a5d301abddbc755781b21a80a577b66413481fcf4208`.
