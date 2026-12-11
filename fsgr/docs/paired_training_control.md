# Shared-state empty-space controls

This is a method-isolation experiment, not a validated FSGR improvement. The
preceding independent-start screen gave mixed validation means and failed the
all-reference gates. Its runs already differed before guidance started, and its
reconstruction/held-out protocols used different GPU models.

The frozen cohort is
`/scratch/qzf7nj/wriva/fsgr_research/20261028_paired_free_space_v1`.
`DECLARATION.json`, `tasks.json`, case `spec.json` files, and `submission.json`
record the exact plan, inputs, source hashes and Slurm dependencies. All jobs use
`ml_at_uva` and NVIDIA RTX A6000. Each case runs its branches sequentially within
one GPU allocation, using separate Python processes.

| Factor | Fixed choices |
|---|---|
| Capture | t02, supplied WRIVA poses |
| Initial training seed | 42, 43; actual initial tensors checked |
| Exposure | reconstruction, held-out |
| Branches per case | zero weight, identical zero-weight repeat, 0.0001, 0.001 |
| Shared prefix | native updates 0–1000 inclusive |
| Branch updates | 1001–29999 inclusive |
| Training recipe | native RGB photometry/ADC, 50,000 initial Gaussians, fixed cameras |
| Auxiliary prior | 16 training-ray samples, maximum depth fraction 0.25, shape detached only in the prior |
| Selection | validation only, pinned DreamSim primary; retain PSNR/SSIM/LPIPS |

The complete native training budget is 30,000 updates. The saved state lies
after the step1000 optimizer update and all native callbacks; the first nonzero
prior strength is at1001. Both zero-weight branches compute the same sampler
and density graph as the active branches.

## State restoration

The ordinary native checkpoint restores model parameters, Adam moments and
counters, schedulers, and gradient scaler. A sidecar additionally stores native
density-control accumulators, the training/evaluation camera queues, the camera
sampler's Python RNG, training camera tensors, and Python/NumPy/Torch CPU/all-CUDA
RNG. These states are checked individually by digest.

Native loading replaces Gaussian parameter objects, so Adam parameter
references are explicitly rebound without clearing moments. Loading also sets
the model's step to30000; the runner restores model/trainer step1000 and the
next trainer step1001. Schedulers are loaded. The installed trainer counts
`max_num_iterations` as additional updates on resume, so each branch requests
28,999 further updates. Global RNG restoration happens last, after setup and
state checks.

A prefix probe obtains the next camera and render without any optimizer
update. Every branch must reproduce exactly the first RGB tensor, camera and
free-space sample digest. The canaries run through1201, exercising subsequent
native density refinements. Source and input checks reject changed caches,
images, split/camera JSON or initialization references. The loaded gsplat binary
path and SHA are recorded for full branches.

This runner is verified on canonical zero-distortion WRIVA packs. Native image
caching can replace training camera tensors; exact first-camera/render checks
are mandatory. Applying it to a different parser or distorted-image pipeline
requires checking that pipeline's cache and camera lifecycle.

## Reading the outputs

`collect_paired_free_space.py` retains all cases and missing/failed branches. It
checks restored state, actual final step29999, hardware, CUDA binary identity
within a case, DreamSim parameter hashes, and the unchanged scored PNG pairs.
Each guided branch is compared against **both** zero-weight branches with the
original per-view gate: a lower mean, at least80% of views no worse, and no
increase greater than max(0.001,5% of the reference value). No difficult view or
protocol-specific losing setting is removed.

The difference between two zero-weight branches measures residual trajectory
sensitivity; it is not a confidence interval. Matching initial tensors, full
state, hardware and the first render does not make later CUDA backward/ADC
updates deterministic. Two seeds of one capture also do not establish an
independent-site effect. New reporting-test scores are not used to select these
settings. Any retained method needs fixed-setting capture confirmation and a
declared final reporting evaluation.
