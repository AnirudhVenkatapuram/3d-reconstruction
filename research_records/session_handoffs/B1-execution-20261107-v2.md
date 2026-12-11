# B1 execution continuation — 7 November 2026

## STOP / B6 early synthesis

The master discovered that two B1 CPU infrastructure recoveries (22611991 and
22623410) exceeded PLAN's one-per-phase limit. B1 is closed as
INFRASTRUCTURE_OR_DATA_GAP; B2–B5 remain NOT_RELEASED and B6 synthesis is in
the active base's `b1_master_20261107_v2/B6_GAP_REPORT_20261107.md`. The
original failed jobs, both recoveries and CPU accounting are preserved in
`RECOVERY_CAP_DEVIATION_20261107.md`. The master stopped the workers and
cancelled own CPU job 22632233; partial artifacts remain. No GPU work,
scientific fit or held-out quality result was produced. The main-conference
goal is unmet. A concrete prospective amendment is drafted but NOT approved:
`PROSPECTIVE_RECOVERY_AMENDMENT_DRAFT.md`. No further work under unchanged
plan; the user must explicitly direct any amendment to the recovery rule.

Owner: master. Status: CLOSED_AS_GAP; no B1 PASS, GPU probe, scientific fit, or
causal result. The user approved the recommended staging and asked to continue
through all eligible gates with subagents as useful; understanding is primary,
and the second track targets t02/t04. The current cap and stopping rules remain.

## Changes and evidence

- Archived the previous root instructions/goals/plan under active base
  `b1_master_20261107_v2/ROOT_ARCHIVE.json`. Wrote user-approved sequencing and
  an explicit PLAN amendment: fix six external scene/split identities now;
  defer detailed external loader/camera/mask/teacher/exposure/hash checks to a
  mandatory written CPU gate before B4. No t02/t04 gates are deferred.
- Fixed scene/split identity receipt in that directory, and wrote provisional
  B4 contrast code, tests, LPIPS training-view IDs and coefficient calculator.
  CPU tests use fabricated data only; no B4 outcome or coefficient exists.
- Historical sacct records for four earlier live-feature fits show 11:42–12:42
  allocated hours on one GPU per fit. These old recipes are not the current B2
  path. Per-fit 1-hour ceiling remains a serious unresolved feasibility risk.
- CPU jobs 22611778, 22611866, 22611893, and 22611991 completed 0:0. They
  audited 85/255 historical derived guides; inventoried 195 FSGR files and 605
  distribution records; built 16 B2 CPU configurations with setup blocked;
  and checked train RGB/token/cache/context/camera metadata and teacher hashes.
  Job 22611952 failed because a guard rejected legitimate split-to-canonical
  symlinks; v2 fixed only exact same-capture paths and was job 22611991. Preserve
  both, plus the test/lock modification during the v2 run documented at
  `b1_master_20261107_v2/DISCOVERY_V2_LOCK_CHANGE.md`.
- Prepared source/teacher/route/map/resource/probe components in isolated
  `b1_*20261107*` directories. These pass bounded CPU mocks; the B2 integrated
  probe deliberately remains blocked. Real initialized trainer, complete
  restored state, feature targets, native-vs-wrapper, CUDA gradients, callback
  semantics, exposure, cost and hard process/accounting controls remain open.
  Map-on strategy requires a separate 5M guard. Source and observed metric
  environment have additional provenance limitations.
- Secondary A1 remains a draft with no extra fit or quality score; historical
  t02/t04 reporting source exposure is documented, full old processing and
  selection history uncertain.

## Running jobs, workers, and next decision

CPU Slurm 22612052 completed 0:0; all 24 B2 config combinations passed the
configured target, path, feature and cap checks; see
`b1_master_20261107_v2/B2_CONFIG_RECEIPT_22612052.json`. CPU job 22612225
completed 0:0 and inventoried three candidate LPIPS/DreamSim weight files; its
receipt disclaims actual loading or complete DreamSim weights. No training or
GPU execution occurred. Two bounded workers may be preparing B4/B5 drafts and
Slurm environment checks; inspect collaboration status before duplicating.
CPU 22617004 has since completed 0:0 and serialized all 24 paused B2 configs;
`FULL_CONFIG_RECEIPT_22617004.json` records their individual hashes. These
must be compared with active config objects under a reviewed, explicit target/
output-path replacement policy; the receipt is not yet an executable lock.
CPU Slurm 22631907 is PENDING or RUNNING at this update, testing the
setup-identity repair v2 and two-capture calibration v2 with synthetic fixtures.
The suite may call native Trainer.setup with a synthetic pipeline and temporary
checkpoint, never the actual research model or data. Inspect `squeue` and
`sacct -X`, review both suite outputs and preserve failures before proceeding.
Two prior login import attempts stalled and were interrupted with exit 130;
they did not reach the fixtures.
CPU audit 22621258 completed FAILED 1:0, with 16 C-arm passes and eight N/Z
import failures. Versioned failed-row recovery 22623410 completed 0:0 with all
eight N/Z rows passing; `LIVE_CONFIG_JOIN_22621258_22623410.json` joins all 24.
CPU 22625781 completed 0:0; `RECONCILED_CONFIG_RECEIPT_22625781.json` verifies
48 repeat-specific config/output contracts for the reconciled v7-pure source.
The subsequent setup-hook identity repair is a different source version and is
not validated by that receipt. Preserve the original errors and all recoveries.
The A1 gate candidate passed seven synthetic CPU checks and did not release
the method track. The combined startup probe remains blocked; its serial CPU
suite passed but retained parent-death/watchdog failures and unverified cgroups.
Subsequently CPU 22612736 verified the discovery binding catalogs' file hashes;
CPU 22613581 passed all 40 B3 config/stand-in strategy checks. A real import
collision in the unified B2 provider was reproduced and preserved; the isolated
subprocess repair and N/Z probe candidates have CPU receipts but remain blocked.
All current phase/receipt details are in `B1_PROGRESS_LEDGER.md`. During this
continuation, workers may be preparing canonical full-config serialization and
a growth-event timing probe; inspect their status before duplicating work.
At the latest check only unrelated interactive Slurm job 22630513 was present;
it was left untouched. Recheck rather than assume it is still active.

Continue B1: review CPU config results, integrate/freeze actual source/input and
trainer/teacher/restore contracts, B2/B3 child specifications and analysis,
and hard allocation/time guard; finalize A1 prerequisites separately. Only a
written B1 PASS opens B2 correctness probes, within the existing 4 GPU-hour
allowance; GPU scientific arrays require a separate correctness/budget release.
If actual recipe/cap fails, record a gap or adopt a prospectively fixed resource
redesign within the authorized envelope, with no quality-based selection.
See `b1_master_20261107_v2/B1_PROGRESS_LEDGER.md` for exact evidence and limits.
