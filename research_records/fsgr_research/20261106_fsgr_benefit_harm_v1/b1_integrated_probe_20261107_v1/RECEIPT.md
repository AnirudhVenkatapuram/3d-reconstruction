# Integrated B2 map-off correctness candidate

Owner: trainer integration worker. Date: 2026-11-07. Status: NOT RELEASED.

This isolated version copies the previously frozen probe, provider, controls,
and B2-only population guard. `control_scope.py` composes installation in this
order: population boundary/operation guard → fitting-only teacher guard →
five-route adapter. The native ADC callback is preserved and wrapped by the
route adapter; resource boundary callbacks run immediately before and after it.
The code supports B2 map-off controlled feature arms only; it refuses map-on
FeatureSteeredStrategy. Provider config checks now require `max_gaussians=0`.

`durable.py` creates exclusive event and abort files, flushes and fsyncs each
record, and fsyncs the directory for newly created files. The probe creates a
fresh spec-matched output directory and preserves failures in an exclusive
receipt. It locks the resource guard, scope, sink, teacher, route and other
candidate source paths in the prospective spec. Task identity must match the
capture, seed, repeat, arm and map-off row. The GPU tensor output is opened
exclusively and fsynced. Sinks themselves do not supply Slurm accounting.

Fourteen CPU tests passed: 3 release-gate, 2 fake-gradient-observer, 3 paired
audit, 3 provider fake-config, and 3 composition/durable tests. The composition
uses a fake teacher and fake rasterizer with real installed gsplat DefaultStrategy
and Nerfstudio callbacks; it observes the before-iteration/before-ADC/after-ADC
order and confirms a mocked population abort leaves a durable marker before
teacher use. These are not actual restored trainer or GPU tests.

Three independent blockers remain in source: the master B1 approval receipt
hash is unset, `PROBE_IMPLEMENTATION_READY=False`, and
`PROVIDER_IMPLEMENTATION_READY=False`. No execution or submission follows.
The following must be addressed before a new reviewed version could release:

- Exact frozen source/executable, data, teacher, guide and checkpoint identities;
  actual setup, complete restored state, first image/photometric loss, and
  training-only teacher context must be checked. No approved release exists.
- Enforce Slurm job wall time and the *global* two-GPU concurrency limit, and
  account for allocation time, setup, failure, recovery, scoring and cleanup.
  The current timer starts after setup/restore, checks only retrospectively,
  and cannot enforce the 4-GPU-hour correctness cap.
- Verify real callback order, signed/absolute raster gradients, parameter
  gradients, visibility, scaler and guard operation on GPU. Check N/Z and the
  other prescribed controls; C-arm mock parity alone is insufficient.
- Add a prescribed growth-event probe and a later-population timing sample;
  step 1001 and instrumented CPU copies do not measure representative growth
  or full-fit cost. Guarding currently begins after setup and restore, so loading
  an oversized checkpoint can fail before it is checked; preserve this as an
  infrastructure/resource failure if it occurs.
- Hash and audit final task/output ownership, failure receipts and accounting;
  the `RUNNING_AT_PROBE` field is not a final Slurm accounting state. Detect and
  avoid duplicate jobs before any submission.

No scientific fit, quality evaluation, actual GPU probe, or job submission was
performed. No historical frozen artifacts or previous candidate were modified.
