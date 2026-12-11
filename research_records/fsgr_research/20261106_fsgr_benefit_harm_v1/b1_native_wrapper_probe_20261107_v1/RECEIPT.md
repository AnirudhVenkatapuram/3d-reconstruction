# B2 actual native N / disabled-wrapper Z probe candidate

Owner: trainer integration worker. Date: 2026-11-07. Status: NOT_RELEASED.

This separate candidate handles only map-off N and Z at restored step 1001.
The isolated CPU constructor worker requests the **actual N or Z legacy
configuration** and transfers a generated config through the source-pinned
subprocess bridge. `provider_nz.py` requires N to target actual
`SplatfactoModel`, and Z to target `FsgrModel` with feature loss, feature cache,
saliency-weighted loss, map guidance and algorithmic max count disabled. It
does not instantiate or run a feature teacher for either arm. It explicitly
verifies the resulting actual model class and refuses a loaded teacher in Z.

The unreleased probe uses the shared historical complete-prefix verifier. It
observes the first rendered RGB digest, the verifier's historical **whole-loss
dictionary** digest, and a separately computed current photometric scalar and
digest. It checks the separate scalar against the verifier's new scalar digest;
the old record is not falsely represented as an independent historical photo
scalar. A single native Trainer iteration captures actual applied parameter
gradients and the projected absolute gradients/radii consumed by the native ADC
strategy, with the map-off 5M resource guard installed. `paired_nz.py` compares
matching first-state/RGB/loss, parameter gradient and ADC observations without
evaluating held-out quality. Native N is not a relabeled wrapper or feature arm.

Six CPU tests passed in the final serial suite: actual pinned t02/seed42 N and
Z config constructors in isolated CPU subprocesses; a synthetic N/Z restored-
state/first-RGB/photo/gradient/ADC comparison using actual Nerfstudio Trainer
iteration and gsplat callback types; a mismatched-photo refusal; and recipe,
source/signature and unreleased gate tests. The models, checkpoint/sidecar,
data, optimizer and rasterizer used in the step test are synthetic. Real
Trainer.setup, GPU, native rendering, actual gradient equivalence and teacher
absence during an actual Z training step have not been observed.

`SOURCE_LOCK_DRAFT_v1.json` covers 13 local runtime files, not the external
runtime/environment/data/checkpoint sources. The acyclic launcher authority is
separately pinned only by a future master release. Both readiness flags are
False and the authority value is unset. No job was submitted. Historical
watchdog parent-death failures and detached-descendant caveat are preserved in
`WATCHDOG_CPU_FAILURES.md`.

Before a real N/Z correctness run, master must freeze complete source,
environment, exact config, checkpoint, camera/data, row/spec/tolerance and
budget identities; audit the CPU subprocess serialization/trust boundary;
complete the other B1 gates and issue B1 PASS; verify the centralized Slurm
array, two-GPU limit, allocation accounting and actual A6000; and review a new
operational release version. Per-node stat/path behavior and Slurm cgroup
teardown remain unverified. The probe's timed one-step observation includes
instrumentation and is not a growth-event or full-fit benchmark. Final accounting
must include setup, failed work and teardown. C00/C10/C01/C11, CS, map-on and
later timing checks remain separate.
