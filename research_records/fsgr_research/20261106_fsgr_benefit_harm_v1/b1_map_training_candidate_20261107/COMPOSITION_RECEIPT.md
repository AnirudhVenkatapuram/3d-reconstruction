# Map / teacher / route composition receipt

Owner `/root/data_teacher`. Date 7 November 2026. Status CPU MOCK ONLY,
NOT RELEASED. No Slurm jobs or GPUs were used by this worker.

CPU fixture install order: fitting-only teacher guard, map wrapper, five-arm
route adapter, then optional map ADC guard. `python -m unittest -v
test_map_training test_composed_pipeline` passed 8 tests. Real
`attention_error_priority` ran with a mock model and fake rasterizer. All five
route arms retained their mock same-state parameter/ADC parity, and the ADC
callback received the detached priority. Camera/batch/stem mismatch was rejected
before teacher loss; stale projected means, duplicate callback, mismatched map
step, replaced priority tensor, in-place map mutation and a new render before
consumption were rejected by the relevant guards.

The original unprotected behavior is retained as
`test_priority_replacement_is_a_known_unprotected_gap`: without the new guard,
the ADC callback accepted a substituted priority. It remains an important
failure finding, not a released result. The new guard snapshots the exact map,
checks identity and `torch.equal` before calling the original route ADC callback,
and consumes the map only after successful return. Failure must abort the run.

Illustrative CPU-only single-thread microbenchmark (not a Slurm GPU budget or
full worker benchmark): cloning and exact equality of a random float32
518x518 tensor, 5 warmups and 100 timed repetitions, median 0.4688 ms, max
2.6070 ms, extra snapshot 1,073,296 bytes. GPU allocation, asynchronous
synchronization, total training time, full-resolution growth and memory
overhead have not been measured. The prior `TrainMapBinding` may also sort
maps to check the shifted histogram on each invocation; benchmark the complete
path on the target A6000 before projecting scientific fit budgets.

Candidate SHA-256 at this receipt:

* `map_training.py`: `a6fb102770810b499845d1523462c4267f5189f66b81bae89dfaff10adcb2bfe`
* `test_composed_pipeline.py`: `786e0d5c731da40a326dc2f4fb032abf02a9121d2d88ae6c1e325141e9139a8d`
* `test_map_training.py`: `b1768170a284a4b0a6c29b9a26303d8f832fc128ce3d0304fa02c93c906d7079`

Real trainer installation, actual production strategy and geometry guards,
train-only image/teacher input locks, resized-map/offset freeze, restore and
GPU callback/gradient parity, device memory, performance and deterministic
distributed behavior remain unresolved. This receipt does not release B1,
GPU probes or scientific fits.
