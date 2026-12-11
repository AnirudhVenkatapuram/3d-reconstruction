# CPU-only Slurm environment audit preparation

Owner: trainer integration worker. Date: 2026-11-07. Status: PREPARED_NOT_SUBMITTED.

`audit.slurm` requests one CPU, 2 GB, five minutes, account `ml_at_uva` and the
standard CPU partition, with CUDA explicitly hidden and no GPU request. The
audit checks the running job's identity, account, partition and allocated TRES
before doing anything else; it refuses a GPU allocation. It records `scontrol`,
`squeue`, running `sacct -X`, selected Slurm environment variables, procfs
cgroup membership/mounts and signal fields. No secrets or unrestricted
environment dump is intended. Outputs are exclusive and fsynced.

The local simulation starts its own CPU-only watchdog parent and direct child,
records both cgroups/process identities, and sends SIGTERM **only to the parent
it spawned**. It records the child's observed procfs states and cleans up a
surviving validated child group. It does not call `scancel`, signal another
job, simulate Slurm preemption, or verify descendant cgroup teardown. A separate
`audit_terminal.py --job-id <id> --output <fresh-path>` checks squeue is empty
and obtains terminal CPU `sacct -X` fields after the audit job exits; accounting
can be delayed or unavailable and then must remain unresolved.

Four local CPU tests passed, `bash -n audit.slurm` passed, and the Python files
compiled. The local own-process test observed the direct child as a zombie (`Z`)
after parent SIGTERM; this is not a Slurm cancellation or GPU observation.
One read-only `scontrol` inspection of already-running CPU job 22612052 showed
`Account=ml_at_uva`, `Partition=standard-rivanna`, and CPU-only AllocTRES;
that job was not this audit and was not modified. The audit script accepts
`standard` and `standard-rivanna` for that reason.

Master next action, if appropriate after checking queue/accounting and current
plan: submit the reviewed `audit.slurm` under the CPU account, collect its
`cpu_audit_<job-id>/RUNNING_OBSERVATION.json`, then run the terminal follow-up
only after the job leaves squeue. Inspect simulation error/cleanup fields;
`OBSERVED_NEEDS_CPU_AUDIT` is not a pass. Each scheduler call and simulation
captures its own status. Preserve failed or partial results.

Limitations: a single non-array CPU job cannot validate A6000 identity, GPU
TRES accounting, global two-GPU throttling, array throttle representation,
GPU-job cgroups, actual Slurm cancellation/preemption or all descendant cleanup.
The direct-child process simulation is not evidence that Slurm kills escaped
grandchildren. Signal handlers and cgroup namespace semantics can differ across
nodes and partitions. If the audit itself is externally killed before it writes
its final receipt, use its exclusive STARTED record and Slurm stderr/accounting
and inspect any surviving process; do not infer success.

No job was submitted, no GPU was used, and no scientific phase was released.
