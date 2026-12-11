# CPU fixture audit — prepared, not submitted

Owner: `/root/finish_setup`; status: DRAFT_NOT_RELEASED. Tests exact suites in
the two unfinished candidate directories using a CPU Slurm job under
`ml_at_uva` and `standard`, with CUDA hidden. No actual research model, input,
GPU, scientific fit or release. One suite invokes the installed native
`Trainer.setup()` on a **synthetic CPU trainer, synthetic pipeline, and
temporary synthetic checkpoint**, as parent explicitly permitted; other code
paths remain blocked by candidate release guards. It is not real restoration.

Each suite writes exclusive stdout/stderr and result files with fsync and has a
240-second timeout. The parent records all suite statuses, verifies selected
candidate source hashes before and after each suite, and never releases B1/B2.
Manifest covers all Python files and SOURCE_SPEC.json in each candidate, plus
calibration SPEC_DRAFT.json. It does not establish installed dependency closure,
hash all historical linked files, or prevent external concurrent mutation.
Candidate tests must pass on the actual CPU worker and be independently reviewed
before any claim that these candidate versions are ready to freeze.

Two direct login-node attempts previously stalled ~28 seconds while importing
`charset_normalizer` from `/home/qzf7nj/.local/lib/python3.11/site-packages`.
They were interrupted by the worker with Ctrl-C, exit 130; neither reached the
tests and no remaining process was observed. This was a test-infrastructure
observation, not evidence of a failing scientific control or candidate PASS.
The master requested this Slurm package instead; no job was submitted. This
v2 package tests a new versioned setup-repair copy with 48 newly generated
draft contracts. Its fake provider was updated to the `build_config` factory
name required by the revised identity check. The original incomplete candidate
and the prior audit package remain preserved. No setup of the actual research
trainer or model occurs.
