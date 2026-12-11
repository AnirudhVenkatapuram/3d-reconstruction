# CPU audit v2 test-file change during job 22611991

The data worker reported adding a same-name cross-capture rejection fixture to
`b1_discovery_data_audit_20261107_v2/test_audit.py` and regenerating
`LOCK.sha256` after the master submitted CPU audit job 22611991. Filesystem
timestamps show the job output file at 11:21:28 local time and the test and
lock changes at 11:21:46 and 11:21:53 respectively, 7 November 2026. The
previous test/lock bytes were not independently archived by the master, so
their old hashes cannot be reconstructed from this receipt.

The worker states that `audit.py`, `SPEC_DRAFT.json`, and `audit.slurm` did
not change. Their filesystem modification times precede submission; the batch
log records that all four files passed the lock check at start. The executed
audit does not import the test module. Thus this incident limits reproducible
identity of the *test suite and lock at launch*, not by itself the identity of
the input-audit script. Verify the audit/spec digests against their pre-submit
values if recorded and preserve the full batch output and final results. Do not
claim the current lock bytes are the launch lock. No scientific fit is involved.

The worker reported the unchanged audit script SHA-256 as
`eda6957e0bc582144dd864e88d6cfd42e7a821d8313614536bc58aa6679ff1d5`, spec as
`4fc22708c176ddd851230070f53e21b9c7312464086c010b8f7ca2027eb3abd5`, and batch
script as `2e5c75254aaca55e579cc182c016b5ae444791c5f7fd120dc4bbad76a299e8d5`.
The current test hash is
`6e285d80ccb4bd14fceb6d37f4b9d360a426cda8cdd0befe7b997cc316710d89`; the prior
test hash was not captured. These are worker reports, not an independently
archived copy of the launch lock.

Future submitted source/spec/tests/locks must remain immutable; version any
follow-up in a new directory and notify the master before modification.
