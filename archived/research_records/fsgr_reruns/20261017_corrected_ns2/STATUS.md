# FSGR rerun with the existing NeRF environment setup

## Execution outcome and replacement

Preflight **21501105 failed** because the removed CUDA 12.4.1 module left gsplat without nvcc; dependent jobs **21501106–21501117 cancelled**. No training or evaluation completed. This attempt is superseded by [20261017_corrected_cuda128](../20261017_corrected_cuda128/STATUS.md), submitted by the assistant with working Slurm access. The old submit wrapper now forwards to that replacement. Earlier controller-access errors below are historical.


## Update: submitted successfully from the user terminal

The shared submission record now contains 13 accepted job IDs, **21501105–21501117**, beginning with preflight **21501105**. The user submitted from their terminal. No job logs were present at the time of this check, so execution state and success are not yet verified. The launch plan below is now submitted, rather than merely prepared. The earlier socket error describes this assistant session's controller access, not the user's successful submission.


Current snapshot: `20261017_corrected_ns2`. Account: **ml_at_uva**.

Inspected `/home/qzf7nj/slurm_example/conda_example.slurm` and the existing
NeRF/FSGR shell and Slurm scripts. There is no `nerf/scripts` directory;
those scripts are under `wriva_work/scripts` and `fsgr/scripts`.

The updated job uses the existing `slurm_common.sh` helper to activate
`ns2`, with the established direct-path fallback. It does not load a
Miniforge module. It retains the existing NeRF jobs' GCC 11.4 and CUDA 12.4
module setup and explicitly executes `~/.conda/envs/ns2/bin/python`.
There is no installed environment named `ns`; `ns2` is the environment
that contains the required packages.

Validation succeeded: activation selected ns2 Python; PyTorch 2.6.0+cu124,
gsplat 1.4.0, corrected FSGR, and the Nerfstudio model imported. Both Slurm
submission tests passed; shell syntax and source checksums passed. The
previous complete implementation test run passed all 51 tests.

**The actual submission remains blocked.** The new preflight `sbatch`
attempt repeatedly returned `Error creating slurm stream socket:
Operation not permitted` and timed out after 45 seconds. No job IDs were
returned, and no training or evaluation started. This happens while the
submission client contacts the controller, before the job's Conda/module
commands can execute.

The new snapshot contains 60 checksummed source files, including the shared
activation helper. The original snapshot and its submission records remain
unchanged. The old submit wrapper now forwards to this updated run.

Run on a Rivanna login shell with working Slurm access:

```bash
bash /home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_ns2/submit.sh
```

The plan remains one GPU preflight followed by six matched 30,000-step
training runs and dependent DreamSim evaluations. Same intended shared
views, WRIVA poses, seed 42, downscale 4, and all original common training
settings. Source manifest: [manifest.json](manifest.json).
Submission record: [submission.json](submission.json).
