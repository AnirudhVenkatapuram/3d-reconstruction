# B2 Slurm startup envelope candidate

Owner: trainer integration worker; 2026-11-07. Status: NOT_RELEASED.

`allocation.py` checks a prospectively master-pinned B1 receipt, exact spec,
source and budget-manifest hashes; caps previously charged plus reserved B2
correctness allocation to four single-GPU hours; checks Slurm account,
partition, one allocated GPU, scheduler runtime/time limit, and rejects
requeues. It checks an explicitly master-attested complete project registry,
single scheduler array with throttle 2, current array identity and no other
registered live GPU job. Two atomically claimed project slots and unique task
claims remain in place after process exit, including failures. A separate CPU
audit requires absence from squeue and one terminal `sacct -X` row with elapsed,
GPU allocation and exit status before releasing a slot, and writes exclusive
terminal and release receipts. Final elapsed allocation seconds include startup
and teardown; actual accounting availability and site semantics remain untested.

Nine CPU simulated scheduler tests passed, including budget overrun, duplicate
claim, two-slot refusal, terminal-accounting release, and durable startup/failure
records. The first deadline test exposed the inherited SIGALRM issue recorded in
`CPU_FAILURE_01.md`; candidate now refuses unknown inherited signal handlers.
The available shell reported SIGALRM handler None, so this timer is not usable
there without a safe separately reviewed method. A separate parent-watchdog
candidate avoids changing parent handlers, but is not connected yet.

Hard limits: unregistered or noncooperative jobs cannot be controlled or
identified by this code; master must verify a complete project inventory and
single scheduler array throttle before submission. Runtime assertions are not a
replacement for pre-submission controls: a third job already allocated would
already violate the limit. A killed process may leave only STARTED and a held
slot; master must investigate accounting and do terminal cleanup. Source pin is
unset, and scientific arrays are explicitly rejected. No real GPU allocation,
Slurm submission, trained model, GPU time or scientific result was produced.
