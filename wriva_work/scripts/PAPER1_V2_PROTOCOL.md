# Paper 1 controlled benchmark, protocol v2

This version preserves historical packs and results. The primary track is **scene
reconstruction**: renderer training includes the fixed validation/scoring views.
The supporting **heldout** track omits those views from renderer training. Both
tracks use the same calibration image union for each budget, so the heldout track
is target-assisted calibration, not unseen-target calibration.

## Canonical pixels and coordinates

`paper1_v2_prepare_canonical.py` reads each original WRIVA perspective image,
resizes it with OpenCV INTER_AREA to one quarter of its original dimensions,
undistorts once with the WRIVA Brown calibration and an alpha=0 optimal camera
matrix, and saves the full uncropped output grid as lossless RGB PNG. The process
runs before COLMAP/VGGT. All calibration sources consume these exact PNGs.
Estimated calibrations must export zero distortion; they may estimate intrinsics
on the common grid but may not rewarp reference pixels. This is an intervention
using shared reference optical preprocessing, not a fully independent raw-image
calibration benchmark. Per-frame landscape/portrait dimensions are preserved.

Master WRIVA camera centers are centered at their full-capture mean and scaled by
the reciprocal of the largest absolute centered coordinate. Rotations preserve
the WRIVA axes. The same frozen normalization is materialized before choosing
budgets; COLMAP/VGGT coordinates must be similarity-aligned to this frame with
alignment and coverage provenance. The renderer parser performs no further
orientation, centering, or autoscaling. Gaussian initialization therefore has the
same spatial meaning across cells.

Canonical sources and manifests:

- `/scratch/qzf7nj/wriva/paper1_v2/canonical/t02` (100 frames)
- `/scratch/qzf7nj/wriva/paper1_v2/canonical/t04` (300 frames)

Each `canonical_manifest.json` records original image hashes, output hashes,
original/scaled and canonical intrinsics, distortion parameters, normalization,
OpenCV version and transforms hash. Source prep refuses an existing destination.

## Renderer controls

`paper1_v2_run.py` creates the selected method from the installed Nerfstudio
configuration, applies the following controls, records the full requested and
effective config plus package/source hashes, and runs training. Settings never
branch on calibration source.

| Control | Nerfacto | Splatfacto |
|---|---|---|
| Camera optimization | off | off |
| Background | black | black |
| Parser orientation / centering / autoscale | none / none / false | same |
| Parser image downscale / camera resolution scale | 1 / 1 | 1 / 1 |
| Sparse-point loading | false | false |
| Collider | disabled | representation default |
| Initialization | native field initialization | explicit random cloud, 50,000 points, cube side 3 |
| Seed | explicit (42, 43, 44 planned) | explicit, including image sampler and model-local initialization RNG |
| Training iterations | 30,000 | 30,000 |

Splatfacto uses the same culling/densification controls across every calibration
source: alpha threshold 0.1, scale threshold 0.5, gradient threshold 0.0008,
densify size threshold 0.01, absgrad true, warmup 500, refine every 100, alpha
reset every 30 refinements, stop splitting 15,000, stop screen-size refinement
4,000, screen cull/split thresholds 0.15/0.05, 2 split samples, 2 initial image
downscales and resolution doubling every 3,000 steps. These are the installed
Splatfacto defaults and are explicitly assigned. CPU image caching limits VRAM.

For Splatfacto the runner creates a dedicated model-local RNG context. Every
initial Gaussian tensor is hashed before optimization, so equal seeds can be
checked for exactly equal initial means/scales/colors/orientations/opacities
across sources. It records whether sparse seed points were supplied; random
initialization is explicit regardless of their presence. CUDA kernels may remain
nondeterministic; seed replication measures this variability.

No training-time full-image evaluation is scheduled. Final checkpoints are
scored once after training. The 100-iteration GPU smoke is only an integration
and memory check and must never enter the paper's final result table.

## Evaluation and primary metric

`paper1_v2_evaluate.py` renders `test_filenames` and scores full-resolution float
RGB with the same functions for both representations: torchmetrics PSNR/SSIM
with data range 1 and AlexNet LPIPS with normalized [0,1] inputs. Every runtime
GT tensor must match its canonical PNG exactly; differing undistortion, crop or
resize causes an error. It saves rounded uint8 GT/prediction PNG pairs and hashes
each pair. Metrics are computed before PNG quantization.

`paper1_v2_dreamsim.py` computes primary DreamSim on those saved PNG pairs using
**DreamSim 0.2.1, open_clip_vitb32** and the package's own preprocessing. It checks
pair hashes and exact stem identity, records preprocessing, package version and
model tensor hashes, and writes `metrics_dreamsim.json` separately from the
original PSNR/SSIM/LPIPS result. No index fallback is permitted. DreamSim's pixel
quantization is explicitly part of the protocol.

Across-view population standard deviations describe view dispersion; they are
not independent seed or scene uncertainty. Report nominal and registered camera
counts and scoring coverage. Paired six-cell contrasts require identical target
stems and ground-truth pixel hashes. Captures t02/t04 must not be represented as
independent sites without validating site identity.

## Execution

Read-only CPU preflight:

```bash
/home/qzf7nj/.conda/envs/ns2/bin/python wriva_work/scripts/paper1_v2_run.py \
  --pack /scratch/qzf7nj/wriva/paper1_v2/splits/t02/reconstruction/100 \
  --output /scratch/qzf7nj/wriva/paper1_v2/runs/t02/reconstruction/100/wriva/nerfacto/42 \
  --renderer nerfacto --track reconstruction --pose-source wriva --seed 42
```

Append `--execute` inside a GPU allocation to train and score all metrics. The
runner refuses existing outputs; use a new versioned path for a retry. Slurm
entrypoint: `wriva_work/scripts/sbatch_paper1_v2_cell.slurm`, with exported
`NERF_ROOT`, `PACK`, `OUTPUT`, `RENDERER`, `TRACK`, `POSE_SOURCE`, optional `SEED`
and `ITERATIONS`. It uses 1 A6000 GPU, 4 CPUs, 64GB host RAM and an 8-hour limit.
The local DreamSim environment can be overridden via `PAPER1_DREAMSIM_PYTHON`.
The default is the healthy recovery environment
`/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python` (torch 2.6.0+cu124,
DreamSim 0.2.1); its name does not change the benchmark methods. The old
`dreamsim` environment is incomplete and is not used.

Production Nerfacto explicitly requests the native tinycudann backend and refuses
silent fallback. `--nerf-implementation torch` is available only for explicitly
labeled diagnostic runs. The isolated native prefix is
`/scratch/qzf7nj/wriva/paper1_v2/deps_tcnn_cuda128`; the loader requires
`BUILD_COMPLETE.json`. Its build uses pinned tiny-cuda-nn commit
`6bf152571553a9e0b4bbe91dd52c5e760e6bd958`, architectures 80 and 86, ns2
torch 2.6.0+cu124, GCC 11.4 and the available CUDA 12.8 toolkit. The ledger
records submodule commits and compiled library hashes. The cluster no longer
provides the historical CUDA 12.4.1 module. Slurm jobs load CUDA 12.8 explicitly.
No global Conda environment or user-site packages are modified.

Meaningful preflight checks:

```bash
/home/qzf7nj/.conda/envs/ns2/bin/python -m unittest discover \
  -s wriva_work/tests -p 'test_paper1_v2_preflight.py' -v
```

The tests check that heldout leakage, missing reconstruction views, nonzero
calibration-specific distortion, mismatched image grids, missing camera records,
and unfrozen normalization are rejected, and changed image bytes change the
provenance ledger.

For an estimated calibration matrix, run `paper1_v2_check_matrix.py` with repeated
`--pack wriva=PATH --pack colmap=PATH --pack vggt=PATH`, a track, and output JSON.
It verifies shared normalization, exact canonical bytes, and nominal/registered
train/validation/test support; missing targets remain explicit coverage losses.
After training, `paper1_v2_audit_controls.py --run RUN1 --run RUN2 --output JSON`
compares full per-renderer model configurations and seed-matched initial clouds.
Native Nerfacto's `runtime_backend.json` records module classes and requires the
actual density field to be backed by tinycudann before optimization starts.

## 27 October batch-environment recovery

The first production batch completed 90 Nerfacto cells but its 90 runnable
Splatfacto cells failed because the batch PATH selected a user-site Ninja wrapper
while user-site imports were disabled. This is an execution failure, not a
renderer quality result. Historical attempts and the original 216-cell manifest
remain preserved. The current generator shares `paper1_v2_batch_env.py`, which
prepends the ns2 executable directory and checks the native Ninja path/version
before any training. A regression test reproduces the broken wrapper selection.

`experiment_manifest_v2_splat_recovery_20261027.json` selects only those 90 failed
Splatfacto cells, retaining their IDs, 30,000 iterations, seeds, calibration packs,
reference pixels and original frozen renderer/evaluator/DreamSim sources. Retry
outputs use a new directory. A 700-step smoke in the exact batch environment,
including final scoring, package/source equality and byte-identical initialization,
gates two complete production canaries; verified canaries gate the remaining 88.
All recovery jobs use `ml_at_uva`. Submission and source hashes are recorded in
`papers/paper1/splat_recovery_submissions_20261027.json`.
