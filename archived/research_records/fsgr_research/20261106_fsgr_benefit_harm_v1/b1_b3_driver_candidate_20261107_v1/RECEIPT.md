# B3 map-on driver construction/composition candidate

Owner `/root/data_teacher`, 7 November 2026. Status: **CPU FIXTURE CANDIDATE;
RUNTIME HARD BLOCKED; NOT RELEASED**. No actual trainer setup, Slurm job, GPU,
quality metric, fitted model or scientific outcome was run in this task.

`driver.py` provides a prospective CPU-only config constructor interface and
a separately private, fake-trainer composition helper. `prepare_config` uses
the pinned existing B2 constructor contract, rejects visible CUDA and requires
a unique unreleased B3 row. C00/C10/C01/C11 map to the corresponding B2 base;
CS uses the C11 config as a combined-objective **base** and applies the CS
route independently after restore. Config targets remain hard blocked and
output paths are isolated. The CPU fixture tested this interface with a fake
constructor; it did **not** run the actual B2 constructor. `check_config.py`
prepares a future CPU-Slurm-only real-constructor check but was not submitted.

The composed candidate requires a task matching the draft arm, condition and
capture; seed-specific restored-prefix hashes and receipt fields; byte-audited
teacher/catalog metadata; and explicit resource event/abort/cleanup sinks.
It constructs a 0.25 `FeatureSteeredStrategy` from a restored native
`DefaultStrategy`, rejects an algorithmic count cap and existing map state,
then composes the actual candidate input-binding and teacher guards, half-shift
map hook, B3 global 5M resource wrapper, specified route adapter including CS,
and stale-map ADC guard. The external geometry contract must explicitly say
full-frame, already-undistorted and frozen; the guard compares capture, fitting
stem, camera/batch indices, full dimensions, downscaled image/render/mask
shapes, intrinsics within a separately specified bounded tolerance, distortion
and camera-optimizer state. Such an attestation is not independent proof of
the camera/data processing; actual source, hashes, loaded tensors and geometry
must still be verified. The trainer is discarded after the scope or any error.

Five CPU fixture tests passed: fake B2 constructor contract and CS-to-C11 base;
missing lock, unsupported geometry and mismatched camera rejection; missing or
wrong restore/catalog identity rejection before strategy mutation; aligned and
shifted CS composition through real CPU feature-strategy refinement with fake
teacher/raster/data; and a test-only resource abort whose original exception is
preserved while failed map cleanup is recorded. No real prefix is restored.
The prior separate half-shift fixture covers the other four routes, but it is
not a real-trainer/GPU integration test of this driver.

`CPU_FAILURE_01.md` preserves an initial fixture failure: a generic import
resolved the B2 resource guard instead of the B3 map-on guard. The test now
imports B3 by exact path. The production candidate receives dependencies by
injection, so **full module origin, code and executable hash verification is
still missing**. `check_frozen_locks` is a provisional metadata shape check,
not an authenticated source/data/decision gate. `open_runtime_scope` remains
unconditionally blocked even if metadata is fabricated. The `ExitStack`
candidate records pending map/route cleanup failures while preserving a tested
resource-abort exception; a robust audited handling of all context-exit and
sink failures is still required. Global gsplat alias patching also requires
single-process ownership and verified scheduler concurrency.

Before B1 can pass, master must review/freeze an actual B3 source/input/geometry
lock, authenticated loader and dependency identities, real full B2/B3 provider
and failure/sink handling, and row-level specs. Before B3 scientific fits,
the ordered B1/B2/B3 gates, restored-state checks, actual A6000 teacher/CS/map/
resource/gradient correctness, actual geometry, altered selections and runtime
budget must pass. This candidate does not close those gates.
