# Scheduler recheck — 6 November 2026

Slurm socket access restored: `squeue`, `sacct -X`, and `sinfo` succeeded. Prior to submission, squeue showed only unrelated interactive job 22553868; it was left untouched. Accounting showed no new understanding-study jobs. Standard CPU partition was listed up.

Submitted CPU bookkeeping check 22554298 with account `ml_at_uva`, partition `standard`, one CPU, 1 GiB, two-minute limit, no GPU. Script: `cpu_check.slurm`; output: `slurm-22554298.out`. Last observed state PENDING, reason None; submission is not a completed execution. Follow up with `sacct -X -j 22554298` and inspect output when complete. No scientific jobs or probes were submitted. U1's data, novelty and implementation gaps remain; U2 remains closed.

Final accounting: COMPLETED, exit 0:0, elapsed 00:00:02. Output confirms `standard-rivanna`, `ml_at_uva`, host `udc-aw32-24c0`. CPU execution is verified.
