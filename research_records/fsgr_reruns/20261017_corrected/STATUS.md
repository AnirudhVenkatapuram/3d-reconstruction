# Corrected FSGR rerun — 2026-10-17

The current launcher is [20261017_corrected_ns2](../20261017_corrected_ns2/STATUS.md),
which explicitly uses the existing NeRF Conda activation helper without a
Miniforge module load. The command below forwards to that new snapshot;
the original source snapshot and failed-submission records remain intact.

**Implementation and submission plan are ready. No job ID was obtained, and GPU training/evaluation has not run.**

The attempted `sbatch --account ml_at_uva` preflight could not create a Slurm
controller socket in this session. It repeatedly returned
`Error creating slurm stream socket: Operation not permitted` and was terminated
after 45 seconds. `squeue` encountered the same socket restriction. This is a
session network restriction, not an account rejection from Slurm.

The accepted-jobs map in [submission.json](submission.json) is empty. The full
command and controller-access errors are retained there. No dependent training
or evaluation jobs were attempted.

## Ready-to-submit command

Run from a Rivanna login shell that can reach Slurm:

```bash
bash /home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected/submit.sh
```

The wrapper explicitly uses the ns2 interpreter and account **ml_at_uva**.
The default system `python3` here is too old for this code. No further source
preparation is needed; the submitter verifies the prepared source checksums.

## Changes and validation

- Restored VGGT gradients to rendered RGB while keeping the guide frozen and in eval mode.
- Kept GT feature precomputation under `no_grad`.
- Added optional activation checkpointing (enabled for this rerun) to limit guide memory.
- Corrected saliency sampling across all three training resolutions, using the same pixel-center convention as the photometric map resize.
- Normalized saliency L1 weights to unit mean; the explicit legacy switch remains available.
- Rejected failed/partial pretrained-weight loading instead of returning random weights; stopped silently swallowing guide-forward errors.
- Applied fixes to both the installed `~/nerf/fsgr` copy and the repository copy.
- **51 tests passed**, including production RGB-to-guide gradients, beta-sensitive gradients, resolution/edge sampling, pretrained-weight failure handling, and simulated Slurm account/dependency/resume behavior. See [test output](../../fsgr_investigation/fix_tests_final.txt).
- Both stock Splatfacto and corrected FSGR training command lines parse successfully in the production environment (`PYTHONNOUSERSITE=1`). Bash syntax and `git diff --check` pass.

GPU-specific validation is prepared but **not yet executed**. The preflight checks
finite nonzero RGB gradients through the actual pretrained VGGT at 518×518,
real saliency registration, and a three-step full-model training smoke test.
Only a successful preflight releases the longer runs.

## Planned runs

Same intentional shared training/test views, WRIVA poses, downscale factor 4,
seed 42, 30,000 steps, and original common renderer/optimizer settings.

| Variant | Saliency L1 | Densification lambda | Perceptual beta |
|---|---|---:|---:|
| A0 Splatfacto | off | 0 | 0 |
| A0 FSGR control | off | 0 | 0 |
| A1 | normalized | 0 | 0 |
| A2 | off | 2 | 0 |
| A3 | off | 0 | 0.1 |
| A4 | normalized | 2 | 0.1 |

Thirteen jobs total: one preflight and six independent train→evaluate chains.
Each requests one A6000 under `ml_at_uva` on `gpu`. Training has a 24-hour
limit, preflight one hour, and evaluation four hours. Evaluation automatically
computes PSNR/SSIM/LPIPS and DreamSim `open_clip_vitb32`, validates checkpoint
step and test stems, and writes a per-variant metrics sidecar here.

The [manifest](manifest.json) records 59 source-file checksums, the VGGT weight
revision, dataset/cache index checksums, all settings, and output paths. The
snapshot contains FSGR, VGGT source, and metric scripts. Existing checkpoints
and metrics are preserved; new outputs are under:

```text
/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100_train_incl/fsgr_corrected_20261017_corrected/
```

This rerun includes the normalization change explicitly; it is not solely a
two-line gradient/coordinate correction. Beta stays at the original 0.1 so its
newly active effect is measurable. No new sweep, seed matrix, geometry
initialization, camera changes, or altered view split is included.
