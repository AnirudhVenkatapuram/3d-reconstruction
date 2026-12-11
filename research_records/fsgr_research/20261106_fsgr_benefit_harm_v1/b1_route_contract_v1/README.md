# B1 same-state route contract, v1

CPU tensor selector for the planned controls. It accepts separately captured
photometric and combined signed projected gradients and actual rasterizer
absolute-gradient outputs from one identical state. It returns the proposed ADC
statistic and parameter-feature switch, including CS's single global norm ratio.

This is not connected to the trainer, and cannot establish that captured tensors
correspond to the same state, visible candidate population, scaler, optimizer or
camera. It does not construct gradients, handle clipping or update parameters.
The actual native rasterizer's per-pixel absolute aggregation must be audited;
calling `abs` on an aggregated signed tensor is not a valid substitute. GPU
correctness, state restoration, gradient parity, nonzero manipulation, resource
and teacher checks remain mandatory. No scientific run is authorized here.

The selector is a versioned prototype for B1 feasibility, shared by the C10
candidate only as a proposed route. It does not assert a held-out improvement.
The adapter requires `radii` in the native unpacked shape and uses `radii > 0`
as the CS norm mask. This follows the inspected gsplat default strategy, but
actual runtime shape and visibility equivalence remain unverified.

`route_adapter.py` is an additional candidate adapter derived from the earlier
F/R/S prototype. It obtains photo and combined statistics on the same graph with
two extra backwards for every arm. It is deliberately not wired into any launch
path. Its behavior on the actual renderer, callback chain, scaler, optimizer,
teacher and CUDA must be proven by the planned correctness checks before use.
It fail-closes if the ordinary backward's absolute statistic differs from the
corresponding captured objective, using constructor tolerances. The default is
exact; any nonzero tolerances must be frozen before quality outcomes. This check
helps detect omitted loss contributions or numerical differences, but is not a
proof that every optimizer parameter or hidden state has identical gradients.

`teacher_data_guard.py` is a separate adaptation of the earlier U1 guard for
the five B arms; its origin and limitations are recorded in
`TEACHER_GUARD_ORIGIN.json`. The CPU mock composition in
`check_composed_guard.py` installs the teacher guard before the route adapter.
Those mock checks cannot validate actual teacher files, caches, fitting-view
membership, training callbacks or runtime RNG behavior.
