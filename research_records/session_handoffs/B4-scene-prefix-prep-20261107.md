# B4 external scene and prefix preparation — 7 November 2026

Owner: master; status: CPU audit pass within scope, batch probe running,
12 prefix rows staged; B4 NOT RELEASED. Active core44 22644544 continues.

`local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/
b4_scene_prefix_preparation_20261107_v2/` contains AUDIT_REPORT.md,
AUDIT_RESULT.json, INTRINSICS_RESULT.json, candidate_parser.py,
PREFIX_DRAFT_MATRIX.json, prefix_worker.py, prefix_array.slurm and source locks.
Audit job 22650620 COMPLETED 0:0 with exact image headers and one decoded sample
per split, fixed IDs, parser/config/camera sizes and supplied COLMAP point counts
for six scenes. Native datamanager tests sample image files; no model fitting or
quality was performed. No foreground masks configured. CPU scaling job 22650756
COMPLETED 0:0: source-to-loader zero-origin proportional camera intrinsics match
within max 5.62e-5px across every training camera. train and truck use prior
hash-pinned corrected camera files, original pixels and points symlinked.
Full data/teacher hash and target exposure not yet verified. Official supplied
SfM/points include target views. Upstream resize/crop/pixel origins unknown.

First audit 22650495 FAILED because native MIP360 images_4 camera rounding did
not match image sizes (1236 vs1237 etc). Preserve v1; v2 parser corrects fx,
fy,cx,cy proportionally to actual image dimensions and fixes camera sizes without
modifying source. This is a chosen operational convention, not proof of actual
unknown image formation or geometric accuracy.

Prefix draft covers all six x seeds42,43, native Splatfacto 0..1000, supplied
SfM initialization, black background, step1000 checkpoint+sidecar, camera/RNG/
strategy and first-forward digests. GPU array never submitted and hard-blocked
until new version + B4 gate. CPU fail-closed test 22650802 COMPLETED 0:0. Draft
not runtime validated; no prefix checkpoints yet. B4 requires discovery decision,
actual full source/input locks, teacher train-only contexts, GPU prefix and
independent restore correctness and confirmation claim freeze. Global GPU
limit 16 including core44; prefix %12 array cannot run alongside 16 other GPUs.

CPU datamanager next_train/next_eval batch array 22650856 first two tasks FAILED
on torch pin_memory on CPU-only accelerator-free nodes; remaining were cancelled,
all preserved. Versioned CPU-only pin_memory identity diagnostic 22650955 was
submitted and is running/pending as of handoff, max two CPU concurrent. It does
not verify actual pinned memory on GPU. Check final accounting and all six
BATCH_RESULTS_v2/*.json; do not represent pending/failed tasks as passed.

A fail-safe CPU collector 22651001 is queued afterany:22650955 and will write
`BATCH_RECEIPT.json` with all six results/accounting and explicit CPU pin-memory
limitation. It cannot release B4 or submit prefixes. At last check the CPU batch
array and collector were pending. Report audit scope honestly; operational camera
scaling is defined and tested, but upstream resize convention is not known.

## User-authorized prefix execution — 7 November 2026

User authorized six scenes x seeds42,43 native prefixes and required step1000
zero grad2d/count. CPU batch array 22650955 and collector 22651001 COMPLETED
0:0; BATCH_RECEIPT.json reports all six actual CPU train+validation batch checks
passed, with pin_memory mocked only for CPU. Master reduced discovery 22644544
throttle to 14, so the prefix array %2 respects the global 16-GPU project cap.

`b4_native_prefix_execution_20261107_v1/` is the source-pinned execution
candidate; array 22651369 submitted 0-11%2 under ml_at_uva. It verifies input
hashes against historical audit, fixed splits, COLMAP input hashes, CPU batch
receipt, camera convention; runs native step0..1000 with supplied SfM;
requires step1000 grad2d/count exactly zero, then saves checkpoint, sidecar,
strategy/camera/RNG state and first-forward digests. Actual completed prefixes
need independent restore checks before causal confirmation; no B4 causal fits
released. Monitor Slurm accounting and each row, preserving failures; do not
rerun automatically on quality or resource outcomes. Target-assisted SfM and
unknown upstream resize/crop/origin remain disclosed.

Array 22651369 0-11%2 submitted; CPU collector 22651488 afterany:22651369
checks all 12 checkpoint/sidecar hashes, zeroed ADC buffer evidence and job
accounting, writing `PREFIX_RECEIPT.json`. At submission all were pending.
Last discovery check: four completed, 11 running, remaining 29 pending; active
native Z t02 seed43 was at step24700 of29999, while C00/C10 feature fits were
at about step2400. These are progress markers, not outcomes or ETA guarantees.
