# B1 route prototype CPU checks — 7 November 2026

Status: PASS for small synthetic tensor and fake-rasterizer exercises only.
Neither check runs the real gsplat CUDA renderer, Splatfacto trainer, teacher,
camera data, AMP scaler evolution or any quality evaluation. No jobs submitted.

1. `route_contract.choose_route` produced the prescribed five choices for
   synthetic signed and absolute statistics, with scalar ratio 2 for CS.
   The result did not alias the input. Zero-denominator and nonfinite inputs
   were refused; both-zero norm returned 1 as specified.
2. `CandidateRouteAdapter` was exercised against a one-element toy model and
   custom autograd function that attaches a synthetic `.absgrad`. For every
   C00/C10/C01/C11/CS arm, the applied parameter gradient and the ADC statistic
   matched the toy expectation, including C01's feature-only ADC contribution.
   The simulated callback and adapter uninstall completed.
3. The saved `check_synthetic.py` repeats these checks and verifies the adapter
   refuses a deliberately changed ordinary-backward absolute statistic and a
   detached zero feature-loss fallback. Run:
   `/home/qzf7nj/.conda/envs/ns2/bin/python check_synthetic.py` from this folder.
4. Six teacher-data-guard tests passed in CPU mocks, covering training split/
   camera membership, frozen/eval teacher, RNG restoration, matched GT and
   refusal of a preloaded teacher without verified provenance.
   `check_composed_guard.py` then installed that guard before the candidate route
   adapter in all five arms. Mock same-state parameter and ADC gradient parity
   and intended differences passed. Neither check uses real data or the GPU.

The tests use ns2 Python and CPU tensors. The adapter runs two retained-graph
backwards for each controlled arm and is not wired into a submission path.
Explicitly test real callback timing, actual per-pixel absolute accumulation,
visible masks, hidden state, RNG, teacher freezing, scaler behavior, parameter
gradient parity, memory and wall time on the actual A6000 after B1 release.
The updated adapter supplies a `radii > 0` visibility mask for the CS norm;
the selector accepts this mask or already-prefiltered tensors. Its equivalence
to actual runtime visibility, including shapes and packed modes, remains unverified.
No claim of equal computation or identical CUDA behavior follows from this check.
