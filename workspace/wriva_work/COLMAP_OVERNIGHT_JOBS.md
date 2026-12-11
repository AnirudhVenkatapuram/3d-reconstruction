# COLMAP overnight jobs

Log written by `wriva_work/scripts/colmap_overnight_controller.sh`.

Start with:
```bash
cd /home/qzf7nj/nerf
nohup bash wriva_work/scripts/colmap_overnight_controller.sh \
  > wriva_work/COLMAP_OVERNIGHT_CONTROLLER.log 2>&1 &
```

Track A = COLMAP fix loop on locked contiguous pack.  
Track B = train-includes-test matrix (submitted at controller start).  
Track C = interleaved matrix (submitted after Track A train chain is queued).

### 2026-07-21T00:21:37-04:00
Controller started on udc-ba37-32c0. MAX_ATTEMPTS=4

### 2026-07-21T00:21:37-04:00
Submitting Track B train-includes-test matrix (parallel)...

### 2026-07-21T00:21:38-04:00
WARN: train-incl-test submit returned 1

### 2026-07-21T00:21:38-04:00
Attempt 1/4: FORCE_FRESH SfM max_image_size=1600

### 2026-07-21T00:21:38-04:00
Submitted SfM job 17161741

### 2026-07-21T00:21:38-04:00
SfM job 17161741 FAILED (rc=1). See slurm_logs/colmap_locked_17161741.*

### 2026-07-21T00:21:38-04:00
Attempt 2/4: FORCE_FRESH SfM max_image_size=2000

### 2026-07-21T00:21:38-04:00
Submitted SfM job 17161742

### 2026-07-21T00:21:38-04:00
SfM job 17161742 FAILED (rc=1). See slurm_logs/colmap_locked_17161742.*

### 2026-07-21T00:21:38-04:00
Attempt 3/4: FORCE_FRESH SfM max_image_size=2400

### 2026-07-21T00:21:38-04:00
Submitted SfM job 17161743

### 2026-07-21T00:21:38-04:00
SfM job 17161743 FAILED (rc=1). See slurm_logs/colmap_locked_17161743.*

### 2026-07-21T00:21:38-04:00
Attempt 4/4: FORCE_FRESH SfM max_image_size=3200

### 2026-07-21T00:21:38-04:00
Submitted SfM job 17161744

### 2026-07-21T00:21:38-04:00
SfM job 17161744 FAILED (rc=1). See slurm_logs/colmap_locked_17161744.*

### 2026-07-21T00:21:38-04:00
Giving up: COLMAP QC never passed after 4 attempts.

### 2026-07-21T00:28:14-04:00
RECOVER controller started on udc-ba37-32c0. ATTACH_SFM_JOB=17161742

### 2026-07-21T00:28:14-04:00
Submitting Track B train-includes-test matrix (parallel)...

### 2026-07-21T00:28:14-04:00
WARN: train-incl-test submit returned 1

### 2026-07-21T00:28:14-04:00
Attaching to existing SfM job 17161742

### 2026-07-21T00:32:50-04:00
Monitor armed: Track B resubmitted successfully (jobs 17161800+). Recover PID should still be watching SfM 17161742.

### 2026-07-21T01:02:15-04:00
Attached SfM 17161742 COMPLETED + QC PASS.

### 2026-07-21T01:02:15-04:00
Submitted train=17161985 metrics=17161986 dreamsim=17161987

### 2026-07-21T01:02:15-04:00
Submitting Track C interleaved matrix (last)...

### 2026-07-21T01:43:34-04:00
Overnight fixer: Track B COLMAP train 17161806 FAILED (CUDA no kernel on gpu-b200/rtxpro). Track C train 17161994_0 same. Added --constraint=a6000 to sbatch_colmap_locked_v2_train.slurm.

### 2026-07-21T01:43:34-04:00
Resubmitted Track B COLMAP train=17162479 metrics=17162480 dreamsim=17162481 (a6000; poses from SfM 17161805). DreamSim deps afterok:17162480:17161811:17161838:17161801.

### 2026-07-21T01:43:34-04:00
Resubmitted Track C COLMAP train=17162482 metrics=17162483 dreamsim=17162484 (a6000; poses from SfM 17161993). DreamSim deps afterok:17162483:17161999:17161992:17161989.

### 2026-07-21T01:44:23-04:00
Overnight fixer deep pass complete. Status written to wriva_work/OVERNIGHT_MONITOR_STATUS.md. Recover PID 879783 still watching Track A. FSGR None-layer fix confirmed (precomputes 17161836/17161990 succeeded). Dead Blackwell trains 17161806/17161994 replaced by a6000 jobs 17162479/17162482.

### 2026-07-21T01:46:25-04:00
Track B FSGR fix (train-incl-test): job 17161802 FAILED with
TypeError NoneType in fsgr/feature_extraction.py — VGGT sparse cached
layers leave None holes; structural_layer=0 hit a hole. Fixed via
_resolve_layer_tokens. Cancelled 17161803/17161804/17161812.
Resubmitted FSGR 17161836->17161837->17161838; DreamSim 17161839
(deps afterok:17161807:17161811:17161838:17161801). Recover 879783
and SfM 17161742 left running; other Track B untouched at resubmit.

### 2026-07-21T01:46:46-04:00
Cleanup: cancelled stuck DreamSim 17161839 (still afterok on dead
colmap_met 17161807 DependencyNeverSatisfied). Healthy Track B
DreamSim remains 17162481 (deps include FSGR_MID 17161838).
Also cancelled orphan colmap_met 17161807.

### 2026-07-21T02:26:19-04:00
Track A train/metrics/DreamSim COMPLETED.

### 2026-07-21T02:26:19-04:00
RECOVER controller finished successfully.

### 2026-07-21T04:10:15-04:00
Track A verify: recover PID 879783 ALIVE watching train=17161985 (RUNNING) metrics=17161986 dreamsim=17161987; QC PASS (SfM 17161742); Track C submitted (SfM 17161993; train resub 17162482 a6000). squeue=26 jobs.

### 2026-07-21T04:13:35-04:00
Recover controller was dead (PID 879783 gone). Track A verify: train 17161985, metrics 17161986, dreamsim 17161987 all COMPLETED (sacct); no watcher restarted (nothing left to chain-watch). State file still listed train_metrics_dreamsim stage — left as historical; no resubmit SfM/Track C.

### 2026-07-21T04:13:35-04:00
Still active (squeue): fsgr_locked_v2 17161991 RUNNING; fsgr_metrics 17161838 RUNNING; lv2_exsplit 17161800_0 RUNNING; Track B/C COLMAP a6000 trains 17162479/17162482 and deps PENDING.

### 2026-07-21T04:13:35-04:00
Zombie cleanup: scancel 17161995 (DependencyNeverSatisfied; parent train 17161994 FAILED) and 17162000 (orphan Track C DreamSim; deps include dead 17161995). 17161807/17161839 already CANCELLED earlier.

### 2026-07-21T08:50:00-04:00
DreamSim DependencyNeverSatisfied fix (17162481 train_incl_test, 17162484 interleaved).

Root cause: DreamSim deps included failed WRIVA explicit-split metrics jobs
17161801 and 17161989 (`lv2_exsplit_met`, ExitCode 1:0, ~3s) — logs:
`CONDA_BASE not set and conda not found.` Slurm marks parent FAILED →
`DependencyNeverSatisfied` on pending DreamSim even though COLMAP/VGGT/FSGR
metrics completed and are on disk.

Parent sacct summary:
- 17161801 lv2_exsplit_met FAILED 1:0 (train_incl_test WRIVA metrics)
- 17161989 lv2_exsplit_met FAILED 1:0 (interleaved WRIVA metrics)
- 17162480 colmap_locked_met_tit_a6000 COMPLETED 0:0
- 17161811 vggt_locked_met COMPLETED 0:0
- 17161838 fsgr_metrics COMPLETED 0:0
- 17161999 vggt_locked_met COMPLETED 0:0
- 17161992 fsgr_metrics COMPLETED 0:0
- 17162483 colmap_locked_met_intl_a6000 RUNNING (after array 17162482)

Metrics JSON on disk (7-row DreamSim globs):
- train_incl_test: COLMAP+VGGT+FSGR ready (5 files); WRIVA nerfacto/splatfacto MISSING (17161801 failed).
- interleaved: VGGT+FSGR ready (3 files); COLMAP pending via 17162483; WRIVA MISSING (17161989 failed).

Actions: scancel 17162481 17162484. Resubmit DreamSim without failed WRIVA deps:
- dreamsim_7row_tit_a6000 → 17165831 (no deps; metrics already on disk for 5/7 rows)
- dreamsim_7row_intl_a6000 → 17165836 (afterok:17162483 only; waits for COLMAP metrics)

TODO: resubmit `lv2_exsplit_met` for train_incl_test and interleaved with conda fix for WRIVA rows 1–2.

### 2026-07-21T09:01:22-04:00
WRIVA explicit-split metrics resubmit (slurm_common.sh / conda fix):
- lv2_exsplit_met_tit → 17166238 (train_incl_test)
- lv2_exsplit_met_intl → 17166240 (interleaved)

Retrain configs verified on PACK100 (nerfacto + splatfacto config.yml present both tracks).

DreamSim 7-row supplemental (non-WRIVA rows, prior resubmit):
- dreamsim_7row_tit_a6000 17165831 COMPLETED 0:0 (~2:43)
- dreamsim_7row_intl_a6000 17165836 COMPLETED 0:0 (~0:52)

WRIVA-only DreamSim (sbatch_dreamsim_wriva_2row.slurm; afterok metrics):
- dreamsim_wriva_tit → 17166456 (MATRIX_LABEL=train_incl_test; dep afterok:17166238)
- dreamsim_wriva_intl → 17166457 (MATRIX_LABEL=interleaved; dep afterok:17166240)
