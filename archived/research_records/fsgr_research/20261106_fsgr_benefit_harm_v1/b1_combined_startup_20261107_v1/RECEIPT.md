# Combined startup and B2 correctness candidate

Owner: trainer integration worker; 2026-11-07. Status: NOT_RELEASED.

This isolated package combines source-pinned B2 one-step probe/teacher/route/
map-off resource guard with a prospective Slurm startup and a parent watchdog.
`launcher.py` imports no torch/CUDA; it checks the master receipt, frozen spec,
budget and project registry before allowing the hash-pinned child to start.
Scheduler runtime includes allocation time before Python starts. The deadline
is anchored to the last scheduler query and reserves cleanup time; the child
watchdog uses that absolute deadline and does not change parent signal handlers.
Final CPU `sacct -X` accounting records whole allocation elapsed multiplied by
one allocated GPU, including startup, child, failure and teardown. An atomic
two-slot cooperative lease and task claim are held until terminal CPU review;
the Slurm central array must also have a scheduler throttle of 2 before allocation.

The receipt-hash cycle is removed by a separately master-controlled
`launch_authority.py`: freeze sources/spec first, issue a receipt referencing the
spec, then pin the receipt hash in a separately audited launcher authority. The
authority file is intentionally excluded from the spec's source map. It and
the Slurm script must be independently pinned and reviewed by the master CPU
release; a user-supplied authority is not proof of approval. This candidate's
authority value is None and both provider/probe readiness flags are False.

Thirty-one CPU tests passed in the final serial suite, including a mocked Slurm
preflight → real local CPU child → simulated terminal-accounting release;
guard/teacher/route callback composition; deadline and failure markers; and
source/budget/lease refusals. No actual Slurm GPU allocation was used. The final
serial parent-death test observed the direct child state `Z` (zombie), while the
grandchild survived until explicit test cleanup. Earlier combined tests produced
one unexplained direct-child visibility failure and one procfs observation-race
error; see `WATCHDOG_CPU_FAILURES.md`. A later passing test does not erase the
first failure. Parent-death cleanup remains unverified.

Required before any prospective execution:

1. A master CPU B1 PASS must validate all source/data/teacher/guide/restore
   locks, immutable budget and full project GPU inventory, and independently
   pin the launcher authority, its receipt and actual Slurm script. The current
   source and input task specs are drafts, with no release receipt.
2. Verify scheduler output formats, A6000 identity, Slurm array `%2`, account,
   partition, time limit, cgroup setup and actual `sacct -X` allocated TRES on
   the live cluster. A cooperative lease cannot constrain unregistered jobs;
   master must establish complete inventory *before* allocation. Lease/task
   claim cleanup requires terminal audit; crashed processes can leave claims.
3. Test Slurm preemption/cancellation and cgroup teardown of direct children and
   descendants. Linux parent-death signals do not propagate to grandchildren;
   escaped process groups and abrupt parent death can leave descendants or only
   STARTED records. Never release a slot on process exit alone.
4. Verify complete actual trainer state, first image/loss, teacher and real
   CUDA gradient/absgrad, scaler, visibility and ADC parity across all required
   arms. Native/wrapper and actual map-on controls remain separate. The resource
   guard supports only map-off DefaultStrategy. Provider and probe are still
   explicitly blocked and have no real-GPU receipt.
5. Create a separately frozen growth-event/later-population correctness and
   timing probe. This candidate's single heavily instrumented step 1001 cannot
   estimate full-fit cost; its in-probe timer starts after setup, whereas final
   Slurm allocation accounting includes it. GPU hour caps include failures.
6. Verify `launch_authority.py` and its job-script pin as the external trust root
   on the actual execution environment, including Python module resolution.
   It is not self-authenticating. Detect duplicate submissions before submission.
   Exceptions before a trusted STARTED receipt rely on Slurm stderr/accounting;
   abrupt kills may leave only STARTED and require master investigation.

No new Slurm job, GPU work, scientific fit, quality evaluation or phase release
occurred. Existing frozen candidates and historical outcomes were preserved.
