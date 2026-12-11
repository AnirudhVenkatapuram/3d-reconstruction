# LPIPS/VGGT train-only RGB-gradient calibration candidate

Owner `/root/data_teacher`. Date 7 November 2026. Status: CPU-TESTED CANDIDATE,
**HARD BLOCKED AND NOT RELEASED**. No GPU, job, real teacher, scientific
outcome, held-out image or evaluation metric was accessed in this work.

`SPEC_DRAFT.json` lists the existing 16 fixed training-view identities and their
recorded input hashes: eight each for t02/t04, using the seed-42 step-1000
prefix metadata. All actual camera indices, measured gradients, row release
hashes and Slurm IDs remain null. `calibration_candidate.py` verifies those
view IDs and hashes against the pinned discovery input receipt and requires
disjoint fitting/held-out identities. A separate identity helper checks actual
train dataset stems, camera and batch indices, selected-view membership and the
selected fitting image's bytes **before** the feature teacher is invoked.

The isolated measurement helper is intended to reuse the actual FSGR
`model.get_loss_dict` matched-GT path and its `perceptual_vggt` scalar, which
already includes beta=1e-5, and compare its gradient with unweighted LPIPS-Alex
with respect to the **raw rendered RGB tensor**. It applies the model's fitting
GT/background/mask operations and requires BCHW `[0,1]` LPIPS inputs with
`normalize=True`. It requires frozen, evaluation-mode VGGT/LPIPS modules and
finite, nonzero feature and LPIPS RGB-gradient norms, uses `autograd.grad`
without optimizer steps, and checks an externally supplied full-state digest
before/after. On any error the trainer must be discarded, not silently reused.
The helper must execute before the route adapter zeros any arm's feature
loss. It uses the source-pinned existing `lpips_calibration.py` arithmetic:
ratio of the two medians across all 16 views, not a sweep or ratio-per-view
average. The observed official candidate source and weight digests are recorded
in the code; their identity alone does not establish correct runtime loading.

`verify_launch_locks` is only a provisional metadata preflight. It requires an
externally pinned launch lock, B1 PASS, frozen source/data/prefix/metric/budget
records, exact expected source/component roles and file hashes, both seed-42
prefix metadata/checkpoint/sidecar identities, fixed view and discovery-audit
hashes, positive remaining correctness allowance within the four-hour cap and
an attested project GPU inventory. Such metadata cannot authenticate its own
authority or replace actual scheduler, provenance, or runtime verification.
`collect()` is **unconditionally hard blocked** and requires a separately
reviewed new version; fake or self-authored locks cannot start work.

Six CPU fixture tests passed with CUDA hidden. They exercise the real pinned
16-view metadata without opening source image pixels, synthetic train/held-out
and camera identity rejection, a masked toy feature/LPIPS gradient with known
norms, zero and nonfinite refusal, changed-state refusal, ratio arithmetic,
missing component locks, and the public hard block. The toy teacher/LPIPS
modules are not VGGT or TorchMetrics and do not test their CUDA paths.

## Still required before any real probe

* A master B1 PASS and source/environment/data/teacher/prefix/metric locks;
  actual loaded VGGT and LPIPS state/weights must match, not merely the paths.
* An actual trainer/view provider that selects only the fixed train images,
  verifies source bytes and camera/batch identity without fetching held-out RGB,
  and a full digest of parameters, gradients, optimizers, schedulers, scaler,
  strategy, RNG, cameras/queues and relevant side effects.
* A verified seed-42 complete checkpoint restore and first RGB/photo-loss
  parity. The teacher guard must be installed before lazy-loading VGGT; the
  frozen teacher can then be initialized with RNG preserved before the measured
  state digest. Existing guard refuses an already-loaded unverified teacher.
* A pinned TorchMetrics/LPIPS adapter and transform whose runtime module state,
  normalization, reduction, resizing, mask/background handling and memory use
  match the frozen B5 objective. These are not proven by the toy tests.
* Real A6000 gradients, callback ordering and state-mutation checks, with every
  allocated second (startup, failure, cleanup and recovery) counted within the
  shared B2 four-GPU-hour preparation/correctness allowance. The gradient norms
  and `torch` checks can synchronize the device and add nontrivial cost.

The historical discovery v2 CPU audit had a test/lock change during execution;
its incident and limitations remain recorded. This candidate does not decide
B1 PASS, open B2, or claim a coefficient.
