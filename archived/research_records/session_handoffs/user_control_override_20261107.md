# User control override and real-trainer smoke — 7 November 2026

Owner: master, single session. Status: IN_PROGRESS; scheduler pending/running.

User waived the B1 phase-wide recovery cap and removed the one-GPU-hour-per-fit
budget gate; preserved prior deviations/failures. User changed CS to visible
absgrad norm matching, requested mean-centered map growth multiplier, dropped
C01 and deferred shifted-map, directed cache equivalence check and six-arm t02
seed-42 step-1001..1100 real-trainer smoke. Root GOALS and PLAN have appended
amendments. Other scientific/data release gates remain; no scientific fit is
released by the diagnostic. See active base
`user_override_20261107_v1/CONTROL_SPEC.md` for causal/statistical limits.

Work: versioned `controls_v1` contains revised route_contract/adapter and
centered feature_steered_strategy plus priority-source copy. It is a candidate,
not integrated/released production. CPU job 22635028 COMPLETED 0:0 with five
synthetic checks. Centering gives mean *multiplier* 1; mean reciprocal threshold
is not generally equal to baseline; no equal growth/count guarantee.

CPU replacement job 22635010 runs the old 24-constructor/48-repeat C01 matrix
in a fresh versioned directory, with original failures/cancelled records intact.
It does NOT audit new CS, map or final runner. It was RUNNING with completed
rows passing at handoff; dependent receipt job 22635094 runs after any outcome.
Check sacct/receipt; do not mark updated scientific configuration 100% audited.

Real-trainer array 22635049 runs N/Z/C00/C10/C11/CS with array throttle 2,
A6000, ml_at_uva, independent fresh directories; at handoff PENDING Resources.
Originally requested three hours/task; reduced while pending to 90 minutes by
scontrol (timeout, not fit budget). `smoke_v1/LOCK.sha256` pins sources.
Scope: real checkpoint/sidecar verifier, live matched_gt teacher, route adapter,
per-step timing and counters, cache comparisons, 5M growth guard, ADC step
1100. A dependent CPU collector 22635085 afterany creates RECEIPT.json. Source
requires review of diagnostics/failures. Collector is conservative: it cannot
prove full-tensor parity, per-parameter feature gradients, integrated map, or
post-ADC timing. Initial parameter SHA matching can establish exact equality if
it occurs; hash inequality cannot quantify numerical tolerance. Separately
trained arms' states may diverge before step 1100; do not require cross-trajectory
ADC accumulation to remain identical. CS norm is tested internally per-view.
The cache comparison is only sampled encountered images at this training stage;
cache uses historical Lanczos and matched GT uses bilinear and trainer-specific
preprocessing. No cache replacement has been implemented or assumed valid.

Next decision: inspect queue/accounting/events/collector receipts; preserve all
failures; version any fixes. Complete revised new-arm/source/config audit,
complete same-state trainer control checks, feature param-gradient tests,
map-on GPU callback checks and representative post-ADC runtime measurement.
Reconcile feature teacher/cache and freeze updated matrices/specs before any
scientific discovery. Dropping C01 removes the ADC-only 2x2 factorial cell and
weakens the causal interaction estimand. Publication goal remains unmet.

## Subsequent user reversal — 7 November 2026

User restored the historical map threshold tau/(1 + 0.25 * mean priority),
superseding mean-centering. New version `controls_v2_historical_map/` copies
original workspace strategy byte-for-byte (SHA-256 425487fc...503e047b) and
retains revised CS. attention_priority.py is byte-identical to controls_v1.
The centered version remains intact because pending map-off job 22635049 pins
it; that job does not activate the map strategy. No completed real-trainer
receipt exists as of this entry: array PENDING Resources, CPU audit 22635010
RUNNING, collectors 22635085 and 22635094 pending dependencies. Scientific
B2/B3 script generation is conditional on the step-1001..1100 checks passing;
do not treat synthetic CPU results or an unfinished array as such a pass.
Even if smoke finishes, inspect its incomplete instrumentation and map-on and
revised configuration gates before treating it as an integrated correctness
pass. Historical map-on combines spatial targeting and threshold magnitude.

## Draft matrix, CPU teacher comparison, setup receipt — 7 November 2026

User requested draft full merged B2/B3 matrix, CPU token check and completion
of setup audit. `discovery_draft_v1/` stages a 96-row manifest and Slurm array
(2 captures x 2 seeds x 2 repeats x 2 maps x 6 arms, %2 global throttle), pins
controls_v2_historical_map, passes matrix/uniqueness/bash syntax/fail-closed
checks. This is NOT a complete runnable scientific runner: worker deliberately
hard-fails. Prior provider handles map-off only and omits CS; real N/Z map-on,
revised teacher/input/restore/config/runner integration, growth/resource guard,
metrics and release all remain to be implemented and validated. submit.sh is
blocked with commented sbatch. No scientific array submitted.

CPU token job 22635197 COMPLETED 0:0, image_000001 at step 1001 native d=4 and
bilinear 518 input, matched live frozen VGGT CPU float32 versus historical
cached FP16: MSE .5724863409996033, cosine .96132493019104, mean patch cosine
.9577082991600037, max abs 30.843555450439453. Thus user-specified OR threshold
fails; do not patch model.py to reuse old tokens. One image and stage; exact
causes need not be inferred. `token_cpu_v1/RESULT.json`, inputs and source locked.

CPU 22635010 COMPLETED 0:0, 24 rows, 48 repeat checks, no failures. First
collector 22635094 failed Python 3.6 capture_output; repaired version 22635199
COMPLETED 0:0 and wrote MATRIX_RECEIPT_22635010.json. It audits OLD C01 matrix,
not new CS or map-on setup. GPU collector similarly required Python 3.11: old
pending collector 22635085 was cancelled, replacement 22635200 depends afterany
on 22635049. Smoke N/Z completed; C00/C10 running, C11/CS pending as of entry.
At step 1001 C00/C10 compared first live GPU target/cache image_000006 and both
reported mean abs .539945 and RMS .741923, supporting mismatch at that state.
Inspect all job states/receipts before further decisions.

## Calibration, metrics and storage check — 7 November 2026

The current t02/t04 heldout packs use supplied WRIVA input extrinsics, not the
auxiliary VGGT-pose reconstruction. WRIVA export converts source extrinsics to
frames (mean position ENU origin); paper1_v2 canonical preparation applies
normalization from ALL master camera centers, resizes/undistorts source images,
then splits. Manifests label calibration target-assisted: t02 100 full, t04 300
full, including val/reporting. Upstream WRIVA extrinsics production/actual
bundle-adjustment exposure not reconstructed; do not claim proven COLMAP.
Use conservative target-assisted/full-scene normalization disclosure.

Candidate fitting loop disables periodic heldout evaluation and saves final
step29999 + sidecar only; separate B2 post-fit validation scoring candidate
uses open_clip_vitb32 DreamSim and float PSNR/SSIM/LPIPS, blocked/unvalidated.
Primary equally averages views within each run and scenes after replicate/seed
aggregation; worst-20%-view DreamSim is separately retained, not extra-weighted
in primary. Teacher feature forwards single-view input 1x1 at 518. Old cache
comparison did not pass, therefore teacher target remains live.

The original draft result paths were home filesystem, not scratch. A new
`discovery_draft_v2_scratch/` sets all 96 manifest results under
/scratch/qzf7nj/wriva/fsgr_research/20261107_merged_discovery_draft_v2/results;
validation passes, runner remains hard blocked and no scientific jobs queued.
/sfs/weka reports about 12T filesystem available, but per-user/project quota
is unknown; do not infer headroom from df. Prefix checkpoint is 65MiB and sidecar
1.6MiB; teacher weights 4.7GiB, and teacher-bearing full checkpoint size is
not yet measured. Final storage needs real measured output and quota.

Smoke 22635049 N/Z/C00/C10 completed step1100 with duplicate/split/prune and no
OOM; mean 1010..1100 step wall seconds approx .012/.012/2.006/2.021 respectively,
with measurement instrumentation and actual GPU. C11/CS still pending as of
this note. Collector 22635200 waits for full array; no final receipt yet.

## User-directed core32, map test and serializer — 7 November 2026

Root PLAN current execution board now records initial prep/proxy GPU complete,
real FSGR checks in progress, C01 removed, shifted deferred, core32 (24 off / 8
aligned), supplemental64 separately. Core alone lacks execution-repeat and
aligned seed43 replication, limiting inference. `discovery_core32_v1/` has
validated exact rows, scratch paths, historical-map control hashes, separate
%2 Slurm draft wrappers and blocked submit/worker. It is NOT runnable training.
Project GPU max remains two; user only requested scheduler limit inquiry.
`sacctmgr` association ml_at_uva qzf7nj QOS normal, no explicit max TRES;
`scontrol show partition gpu` partition QOS gpu; `sacctmgr ... qos` reports gpu
MaxTRESPerUser=gres/gpu=32. This is a configured limit, not availability or
authorization to break project cap.

Array 22635049 and collector 22635200 all COMPLETED 0:0; receipt status
ALL_ARMS_EXECUTED_REVIEW_REQUIRED. All six 100 steps, same camera order,
step1100 duplicate/split/prune and buffer reset, no OOM. CS 100/100 same-state
absgrad energy checks passed; C11 1010–1100 mean 2.01848069s (median 1.994997s)
with instrumentation, not whole-fit or post-ADC timing. Exact step1001 parameter
hashes differ across requested Z/C00 and C10/C11/CS comparisons; no per-tensor
numerical deltas saved, cannot determine if numerical or structural. Thus no
matching parameter-update correctness pass. Preserve ALL evidence. Receipt in
`smoke_v1/RECEIPT.json`.

Map-on actual C10 step1001 probe `aligned_map_probe_v2` submitted as 22641925,
PENDING Resources (at handoff). v1 job 22641896 cancelled before execution
because source-lock path error; v2 fixes path and retains v1. The test verifies
restored prefix, historical feature strategy, target attention guide for first
camera, live loss, priority sampling/accumulation; one step cannot verify growth
threshold at step1100 or scientific correctness. Check queue/accounting/JSONL.

Native candidate checkpoint_policy calls native save_checkpoint which serializes
full pipeline including lazy registered _vggt; user requested exclude teacher.
`checkpoint_teacher_exclusion_v1/` stages a non-teacher checkpoint filter, keeps
nonteacher pipeline tensors, optimizers, scheduler/scaler and step to enable
resume. Synthetic tests job 22642006 pending. Not integrated or verified on
actual trainer, restore/render parity or byte sizes; cannot promise 100–200 MiB
or <15GiB for 32. Sidecar/RNG/teacher identity remain separately mandatory.

`post_fit_metrics_candidate_v1/` provides synthetic-tested proposed final-step
aggregation contract (per-view, mean, worst ceil20%) but is NOT wired to the
blocked real DreamSim scorer or runner; scientific evaluation remains unproven.
No discovery fit queued. Check latest scheduler states, add real same-state
parameter deltas, real save/reload/model and evaluator checks before release.

## 44-fit and 16-GPU user override — 7 November 2026

User explicitly authorized max 16 project GPUs globally, preferred ml_at_uva,
allowed spinquest_standard and torrey-group where verified and materially faster.
AGENTS/GOALS/PLAN appended; avoid independent %16 arrays concurrently. Account
association `sacctmgr` confirms exact names ml_at_uva, spinquest_standard,
torrey-group (hyphen), partition QoS gpu MaxTRESPerUser 32 GPUs; no allocations
to alternate accounts have been attempted because no speed benefit established.

`discovery_core44_v1/` contains 44 core and 52 secondary rows, scratch output,
%16 array wrappers, validated unique identities and source hashes. Real worker
and submit are intentionally hard-blocked. Core: map-off 24, aligned 16, extra
N/C00 map-off seed42 repeats four. No science submission yet; user authorized
submission only following parameter parity and actual integrated one-step
save/reload/evaluation checks plus valid research/data/metrics gates.

Map test 22641925 COMPLETED 0:0; real C10 aligned on step1001, source-pinned
historical strategy and guide, 11597 visible observations with saliency_sum
4738.578125; no actual refinement at this step. CPU synthetic serializer test
22642006 COMPLETED 0:0, two unit tests; no actual trainer integration established.

`tensor_parity_v1` array 22642505 has arms Z,C00,C10,C11,CS on real A6000
step1001, saving actual parameter gradients and post-update means, scales, quats,
opacities, features_dc (sh0). Collector 22642531 afterany computes all pairwise
requested max/mean abs and cosine with max<1e-4 threshold; inspect its receipt.
As of handoff 0-3 complete, arm4 running. Do not infer hook-specific cause if
large without follow-up. Preserve failure records.

`integration_save_eval_v1` GPU job 22642712 queued, real C10 1001, teacher-
excluded serializer then same-process pipeline model reload, one validation
view RGB PSNR/SSIM/LPIPS and separate open_clip_vitb32 subprocess; expected
scratch summary and checkpoint bytes. It checks parameter reload only, NOT full
optimizer/scheduler/RNG/new-process restore; one view cannot establish full
heldout scorer parity or complete scientific release. It is NOT yet an integrated
44-fit runner. Existing scorer orchestrator is explicitly blocked. Inspect job
logs, events and scratch artifacts, preserve failures and version repairs.

No scientific array has been submitted. No confidence of ≤15GiB total or
100–200MiB final checkpoints without measured final population/teacher-free
checkpoint and quota. If checks pass, continue merged runner and full strict
release preparation; do not release from mere diagnostic completion.

**Numeric parity result:** 22642505/22642531 COMPLETED 0:0; tensor parity receipt
PASS_ALL_REQUESTED_PAIRS, all 40 gradient/updated-tensor tests max <1e-4.
Maximum across all checks 7.11530447e-6 for Z vs C00 means gradient; C10/C11/CS
individual max ≤1.43052e-6. This resolves exact-hash concern for the specified
step/tensors only. User-directed map-on step1001 probe and CPU synthetic
serializer tests also pass; GPU one-step save/reload/eval 22642712 pending.

**Current status:** Scope-limited step1001 parity passed, historical aligned-map
one-step passed, synthetic teacher-exclusion tests passed; one-step real save,
reload and single-validation-view scoring job 22642712 remains PENDING Resources.
It uses same-process parameter reload only; even if it succeeds, optimizer/RNG/
sidecar restoration and full scorer/runner integration need separate validation.
44-row scientific candidate is still an intentional hard stop; no job released.
Estimated start from Slurm was 20:06 local, subject to scheduler change.

**Save/reload test update:** 22642712 FAILED 1:0 after a real one-step C10
checkpoint: bytes 67,589,854; excluded_teacher_tensors 1797; same-process
Gaussian parameter digest verified equal. Failure was KeyError('cam_idx') in
training-only get_outputs telemetry when rendering a validation camera. It was
not an OOM or score; preserve source/output/Slurm and scratch v1 files.
`integration_save_eval_v2` restores original get_outputs before validation and
uses a fresh scratch output; 22643225 submitted. This remains an infrastructure
recovery of the user-authorized preparatory diagnostic (B1 recovery waiver),
not a scientific fit. It tests only same-process Gaussian reload and a single
validation view: full optimizer/scheduler/scaler/sidecar/RNG/new-process restore,
all-view DreamSim identity and actual merged worker integration remain open.

Step1001 numerical parity receipt PASS_ALL_REQUESTED_PAIRS; max 7.1153e-6.
`discovery_core44_v1/RELEASE_GAPS.md` states further safety/science work.
No discovery run has been submitted. Existing account associations are known;
no alternate account chosen because pending nodes are shared resources and no
verified material scheduling benefit is established.

## User-directed merged core44 submission — 7 November 2026

User authorized a final endpoint Gaussian-only fresh-process render without
requiring final optimizer/RNG resume, and auto-submission after the actual worker
one-step end-to-end passes. Previous integrated diagnostic 22643225 COMPLETED
0:0 (same-process reload plus one view). Built actual 44-row worker
`discovery_core44_v1/merged_candidate_v2/worker.py` with separate train/eval
processes and checkpoint+sidecar+training_receipt durable before scoring;
raw inputs rehashed against frozen `prelaunch_freeze_v2/INPUT_LOCK.json` on
full task startup. Train route and map are same as tested; output directory is
row-specific scratch. Full worker source/scripts hash-locked, no quality reruns.

Off smoke 22643847 and aligned smoke 22644134 COMPLETED 0:0 using prior worker
version; 22643909 failed before execution due wrapper checksum typo, preserved.
Final same-worker v2 aligned smoke 22644348 COMPLETED 0:0: step1001 prefix
restore, teacher-excluded 67,589,854-byte checkpoint, full 5-view t02 validation
in a fresh process and open_clip_vitb32 DreamSim, PSNR/SSIM/LPIPS/count summary.
See `/scratch/qzf7nj/wriva/fsgr_research/20261107_core44_worker_smoke_v2/
t02_s42_r0_C10_aligned/evaluation_summary.json`. This is an engineering check,
not a quality result. Input freeze 22644306, teacher-hash 22644419, numeric
parity 22642531 completed. Auto gate 22644515 validated all checks, source locks,
all five val identities, metric finiteness, task/output uniqueness and queue.
It wrote `merged_candidate_v2/RELEASE.json`, then submitted array 22644544 under
ml_at_uva, 0-43%16; receipt `merged_candidate_v2/SUBMITTED.json`. At handoff
all tasks PENDING Resources; recheck squeue, sacct, unique outputs and logs.
No alternative account used. Output root `/scratch/qzf7nj/wriva/fsgr_research/
20261107_merged_discovery_core44_v1/results/core/`; scheduler logs sibling
`slurm_logs`. Final phase state, scores, independent scene confirmation,
statistical precision and paper goal remain unestablished.

**Hardware option:** User permits A100s and prefers avoiding V100s. Core44
22644544 is source-locked to A6000 (Slurm constraint plus exact GPU-name guard);
no modifications to this already-started array. At inspection tasks0/1
COMPLETED 0:0, tasks2–7 RUNNING and tasks8–43 pending. A100s support the already
specified CUDA architecture 8.0, but route parity, state restore and metrics
have not been validated on them for this wave. To use later, prospectively
version/test source, specify balanced hardware assignments and account for the
project-wide GPU concurrency limit; record each GPU and preserve prior results.
