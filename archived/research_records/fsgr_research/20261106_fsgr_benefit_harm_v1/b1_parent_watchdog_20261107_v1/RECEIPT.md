# Parent watchdog candidate

Owner: trainer integration worker; 2026-11-07. Status: CANDIDATE_ONLY.

`watchdog.py` starts a hash-verified fixed child in its own process group and
waits with a monotonic deadline. It does not change the parent's signal handlers.
On timeout it writes an fsynced marker, sends SIGTERM, then sends SIGKILL to the
whole group and waits for the direct child. It pins executable/script hashes,
refuses privileged executables and multithreaded parents, writes exclusive
prepared/started/exit/failure records and uses Linux `PR_SET_PDEATHSIG` to
kill the direct child if the parent dies. This helper by itself is NOT an
authorization gate or a Slurm concurrency/accounting controller.

Seven CPU-only subprocess tests passed: success, nonzero exit, timeout, source
hash refusal, direct-child cleanup after simulated parent SIGTERM, termination
of a SIGTERM-ignoring descendant during an ordinary timeout, and an orphan
audit. The orphan test showed that a grandchild survives abrupt watchdog-parent
death outside Slurm because parent-death signals do not propagate to it; the
test explicitly killed the test process group afterwards.

Limitations: Linux `/proc` and PR_SET_PDEATHSIG are required; `preexec_fn` still
needs independent review and a single-threaded, pre-CUDA parent. A descendant
can detach or survive abrupt parent death. Actual Slurm cancellation/preemption,
cgroup cleanup, scheduler accounting and GPU memory teardown were not tested.
An abruptly killed watchdog leaves STARTED without EXIT or FAILURE; master must
use terminal `sacct -X` and cgroup/scheduler checks before releasing leases.
The child log is not a total GPU allocation receipt. This is not yet connected
to the blocked B2 probe or the separate startup envelope. No GPU, Slurm job,
scientific fit, or publication action was performed.
