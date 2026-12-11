# Preserved combined-watchdog CPU failures

Before test corrections, `watchdog.py` SHA-256 was
`c41ed1e5943963aa4d725135f9f0192ae74fb69827f6f6ccfda4594066f90bcf` and
`test_watchdog.py` SHA-256 was
`8ef37dcbe40d74702aacf707658bee2ae1aad611b20f0cc89d103d8f87832462`.

1. One parallel CPU suite reported the direct child remained visible after five
   seconds in the simulated parent-termination/grandchild test. The test's
   cleanup killed its separate process group. The test did not record `/proc`
   state, so that failure cannot distinguish running, zombie or another state.
2. A subsequent serial suite errored in that same test because a procfs read
   raced process exit and raised `ProcessLookupError`, which the original
   helper did not catch. This establishes a test-observation race, but does not
   explain or invalidate the first observed failure.

Parent-death cleanup remains unverified. Follow-up tests record kernel process
states and treat both ENOENT and ESRCH as absence. Tests explicitly clean up
their own spawned process group. No Slurm/GPU job was used.
