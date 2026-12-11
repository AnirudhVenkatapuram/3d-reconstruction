# B1 route audit — 7 November 2026

Status: IN_PROGRESS; no scientific or GPU release. Read-only review by master.

The existing U1 candidate `u1/source_worker/u2_worker_integrated_20261106_v1/adapter.py`
accepts F, R and S only. It captures the photometric projected gradient through
an extra backward, and substitutes the photometric absolute-gradient statistic
for R immediately before the density callback. F uses the ordinary combined
statistic; S zeroes the feature loss. It enforces one-step accumulation, native
`absgrad`, the `means2d` key and a stable scaler. `route_reference.py` saves and
restores projected `.grad` and `.absgrad` around the extra backward. These are
source observations, not evidence of correct behavior on the trainer/GPU.

The candidate does not implement the full B factorial: in particular C01
(feature in ADC but not applied parameters) and CS (global magnitude control)
need explicit implementation. Renaming old F/R/S to B arms would be invalid.
The CS scalar must be defined for the actual per-pixel absolute-gradient path;
the projected `.absgrad` accumulation is not necessarily recoverable by adding
or scaling already aggregated signed vectors. B1 must establish the precise
available quantities, preserve scaler and callback semantics, and fail closed
if the planned operation cannot be implemented. Equal same-state parameter
gradients, zero/nonzero intended feature gradients, teacher freeze, common
computation and state restoration need an actual A6000 correctness receipt.

The repository contains `configs/wd_r_comparator.yaml` and a WD-R path in
`fsgr/model.py`. Their presence does not establish faithful reproduction or
held-out improvement; the user-authorized improvement track must audit the
implementation, loss scales, initialization and published settings before
considering it as a comparator. Do not select a candidate based on fresh test
outcomes. Existing FSGR beta-zero execution is not the live-graph sham.

Next: inspect actual gsplat backward/absolute-gradient implementation, design
and source-pin the B arms and common-state checks, then integrate with the
data and historical evidence handoffs. No source files or experiments changed.

## Continuation: candidate implementation and remaining constraints

A new, separate candidate under `b1_route_contract_v1/` now implements all
five route choices, including C01 and CS, in an isolated adapter. Each arm
captures photo and combined gradients with two extra retained-graph backwards.
The ordinary backward's native absolute statistic must match the expected
capture within frozen tolerances; disagreement fails closed. CS uses native
`radii > 0` to restrict its global signed-gradient norm in the candidate unpacked
case. Five-arm checks passed on a CPU fake rasterizer, including a deliberately
corrupted statistic and a visible-mask example. This is not an actual gsplat,
trainer, teacher, optimizer-state or GPU equivalence test. Source hashes and
synthetic-only scope are in that directory's `WORK_RECEIPT.json`.

Inspection of the installed trainer shows its scaler step/update happens
before AFTER_TRAIN_ITERATION callbacks. The candidate aborts when the scaler
changes between capture and callback; a correctness specification must account
for this real schedule. The base loss dictionary can also include `scale_reg`
and camera-optimizer losses. A route claim requires checking the full objective
against the captured `main_loss + perceptual_vggt`, not assuming other losses
cannot affect projected gradients. The mismatch guard is an additional fail
closed check; it does not by itself establish full parameter-gradient parity.

The proposed B2 contains 32 live-feature controlled fits, in addition to 16
native/wrapper fits. As rough feasibility context only, multiplying 32 by the
historical low-end 11.7-hour process wall time gives about 374 wall-hours of
single-fit durations before scoring; those old measurements are not GPU billing
and are not a benchmark of this new implementation. A measured representative
probe and a valid prospective budget decision are required. Do not issue a
scientific release, optimize against quality, or pretend the old times are
actual costs for the new controls.

The current model requires a non-None token-bearing guide even in `matched_gt`
mode, where it then recomputes target tokens live. The attention-only cache
does not satisfy this gate. The historical token cache has matching bytes and
schema in its prior receipt but no extraction-weight hash; its values should
only be treated as a gate if the actual live matched-target route is verified
and its limitations disclosed. A cache failure can otherwise silently give a
zero feature loss. The candidate adapter refuses a detached zero fallback in
the synthetic test, but it does not yet verify teacher identity, token/camera
membership or matched GT on the actual training path. See
`local_artifacts/session_handoffs/two_track_teacher_prefix_20261107.md`.

CPU job 22608646 rehashed all four discovery checkpoints, sidecars and current
VGGT model/config against prior expected hashes: 10/10 matched. This is file
identity, not actual complete-state restoration or proof which teacher generated
the historical cache. Historic first-forward `losses` hashes the whole loss
dictionary; it is not a standalone photo scalar. See
`b1_input_hash_20261107/FINAL_RECEIPT_22608646.json`.
