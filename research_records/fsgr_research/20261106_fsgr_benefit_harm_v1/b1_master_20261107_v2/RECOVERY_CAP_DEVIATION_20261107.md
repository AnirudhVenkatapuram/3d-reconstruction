# B1 recovery-cap deviation — 7 November 2026

Owner: master. Decision: B1 INFRASTRUCTURE_OR_DATA_GAP; no B1 PASS or B2 release.

Root PLAN.md states: "One versioned infrastructure recovery per phase may retry
an invalid task within cap". I did not notice that this is a phase-wide limit
when I authorized two distinct B1 CPU audit recoveries:

1. Job 22611952 failed on a legitimate split-to-canonical symlink. Versioned
   recovery 22611991 completed 0:0 and checked recorded image/cache/teacher
   identities. The failure, changed test-lock caveat and recovery are preserved.
2. Job 22621258 completed all 24 rows but failed 1:0: 16 C-arm config
   comparisons passed and eight N/Z rows had a missing `release_gate` import.
   Versioned failed-row recovery 22623410 completed 0:0 for those eight rows.
   The full original, its failure and the recovery are preserved.

Both are infrastructure recoveries in phase B1, so the second exceeded the
one-per-phase rule. All four jobs were CPU-only and did not use images for
quality, GPUs, scientific fits or metric outcomes. This absence of scientific
outcomes does not erase the deviation. The jobs' `sacct -X` states and exact
identities are in `RECOVERY_CAP_ACCOUNTING.txt` alongside this note.

On discovery I stopped both B1 worker tasks and cancelled our own CPU audit
22632233, which had been started after the excess recovery; it left partial
records under `b1_b2_setup_identity_config_cpu_audit_20261107_v1/AUDIT_22632233/`.
It is recorded as CANCELLED with 0 completed row groups at inspection, not as
a failed scientific task. No unrelated job was cancelled. No further B1
recovery or phase release is authorized under the unchanged plan.

The existing CPU checks retain their stated evidentiary scope; they do not
constitute a complete B1 pass. Source/data/teacher/restore/metric/integration
locks remain incomplete and no actual GPU correctness or timing test has run.
The study has not obtained a new causal result and the main-conference paper
objective remains unmet. This is a protocol/infrastructure gap, not a negative
result about feature guidance.
