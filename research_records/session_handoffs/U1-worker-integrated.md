# U1 correctness-worker handoff

Owner: /root/worker. Date: 6 November 2026. Status: REVIEW_REQUIRED; U1 not passed, U2 correctness/science not released. No jobs submitted, no GPU use.

Versioned candidate: `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/u2_worker_integrated_20261106_v1/`; `RECEIPT_WORKER.md` documents source pin, changes and tests. Eleven targeted CPU tests passed; earlier test-path fixture failure retained in receipt. The correctness-only CLI requires the master-frozen U1 PASS, spec/manifest/release and source/input/owner hashes, plus an actual ml_at_uva GPU Slurm job and A6000. No release or trust anchor was made. Probe output directories are separate from scientific outputs. Candidate bounded loop now records first-step loss/gradient/ADC/feature digests and actual map selection event; it is not tested on real Trainer/CUDA.

Remaining: review/freeze actual child specs and input/source/exposure locks; prepare per-probe owners; integrate a globally enforced two-GPU coordinator and actual Slurm accounting/device reconciliation; provide robust classification for setup exceptions before bounded loop (currently Slurm failure/device marker may be all available); verify every required U2 correctness assertion and A/T event collector binding; audit U3 tape/count integration. One U1 infrastructure recovery was already used. Running jobs: none submitted by this worker. Next: master review then perform only the phase-gated checks within approved caps. Candidate source snapshot SHA in receipt; no U1 PASS or U2 scientific release is implied.

## Setup failure and coordination v2

New isolated `u2_worker_coord_20261106_v2/` retains v1 and has `RECEIPT_COORD_V2.md`, source pin `033cf8974e71b38fb5efb80d616b827a50b648c7192c21faeb37f8ca529076a5`. Four CPU tests pass for setup failure recording and missing authorization. No jobs/GPU. Failures before the owner/input lock is verified or hard-kill may have only scheduler/stderr evidence. The global two-GPU limit remains an explicit integration gap: cooperative lock cannot prevent unregistered/non-cooperating work; a central `%2` array with live complete inventory/cross-session coordination is required. The event collector still requires direct scheduler/accounting/device binding. Do not release until reviewed and all prerequisites pass.

## Central array and collector compatibility v3

Candidate `u2_worker_array_20261106_v3/RECEIPT_ARRAY_V3.md`, source pin `8494c0a41aaba9ccd0e795e2672a81d71d12607a35445352b3b941d2ff372ffa`. Twenty-six focused CPU tests pass; no job/GPU. Producer now writes collector-compatible `gpu_type` and canonical Slurm array element ID, dispatches from frozen manifest, and can print (not submit) a single `%2` sbatch argv with a conservative 4h reservation cap. Collector contract/device hashes must be prepared after real probes. Global inventory/coordination, real device/accounting and actual GPU correctness remain open; no U1 PASS/U2 release.

## Trainer and tape fixes v4

Candidate `u2_worker_array_20261106_v4/RECEIPT_ARRAY_V4.md`, source pin `ae86d26e86a11c46b37d5d8da1c282ee9931fdd1a33f00b8c6239f1d49cce04d`. Bounded/one-step loops match native `trainer.step` and `pipeline.train()` sequencing; bounded Z/A donor tapes explicitly finish before scope exit. GPU lease/accounting queries use canonical `sacct JobID`. Fifty-three focused CPU tests pass, including 100-step mode/step assertions and actual gsplat native/guided tape operations on synthetic fields. No job/GPU; no U1 PASS or release. Independent collector must also use canonical `JobID`, and full trainer/CUDA/accounting/global GPU coordination remain open.

## First-step F/R/S/FA route gate v5

Candidate `u2_worker_array_20261106_v5/RECEIPT_ROUTE_V5.md`, source pin `8749073c533c316ac2eaa25335b53cc6dc0006152909b1dae767f414ffce0149`. Fifty-eight focused CPU tests passed; no job/GPU. Producer now records photo-only and consumed ADC digests plus feature raw/applied nonzero flags and receipt bindings. CPU `collect_routes.py` directly queries canonical JobID sacct and validates four same-case route receipts; it emits only a conditional check, no release. Actual Slurm/device, CUDA and full phase gates remain unverified. Bitwise mismatches are inconclusive, never scientific negatives.

Final v5 route-gate correction: require completed steps 1001–1100 and observed growth callback. Final source pin `5556229a9869881261ed3537c489368f4de46d374fe4914fd7f911e1671d59d5`; 58 CPU tests passed in 5.197s. Earlier v5 pin `8749073c533c316ac2eaa25335b53cc6dc0006152909b1dae767f414ffce0149` is superseded. No jobs or GPU.

Final verified v5 source pin `1b3f35eed81d28ed7c4509db91db030580980f80b595802a7adc5e964284bf1e`; 59 tests passed in 3.120s, including rejecting incomplete growth witness. Earlier v5 pins are superseded. No GPU/jobs.
