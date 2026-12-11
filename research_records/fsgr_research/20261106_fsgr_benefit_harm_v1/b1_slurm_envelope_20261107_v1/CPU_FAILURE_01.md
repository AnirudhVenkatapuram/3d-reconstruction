# Preserved initial CPU deadline failure

Initial `test_allocation.py` ran eight tests; seven passed and
`test_deadline_raises` errored after the expected deadline exception. This
environment reports `signal.getsignal(SIGALRM) is None`; trying to restore that
value with `signal.signal(SIGALRM, None)` raised `TypeError: signal handler must
be signal.SIG_IGN, signal.SIG_DFL, or a callable object`. The timer must fail
closed rather than replace an unrecognized inherited C signal handler.

Before the corrective edit, `allocation.py` SHA-256 was
`6d468cf9e6cfa2c8857f728a005f918045e27072279d5e8bb54dfe3267ee2cfe` and
`test_allocation.py` SHA-256 was
`05e273a4f9cbc553bc3b13d9c576054c76933f4d5998fa2c740bdda8e89628e9`.
This was a CPU-only test; no Slurm allocation or GPU was used.
