# Unified B2 teacher-binding correctness candidate

Owner: trainer integration worker. Date: 2026-11-07. Status: NOT_RELEASED.

This new snapshot co-locates the parent Slurm envelope/launcher/watchdog, child
entrypoint, teacher-binding probe/provider, restored-state verifier interface,
camera/token/teacher binding, four route controls and map-off resource guard.
The older startup child would import its older local probe, so passing it only
the newer teacher-binding provider would not establish this composition.

`child_entry.py` first checks the unreleased receipt/spec gate, then
`source_guard.py` verifies exact same-directory module origins, content hashes,
the provider `build(spec)` signature and the teacher-binding control-scope
signature, before invoking the local probe. Parent launcher verifies that its
allocation/watchdog/authority modules are co-located. The checked source map is
`SOURCE_LOCK_DRAFT_v3.json`; v1/v2 are preserved drafts superseded before any
scientific outcomes. This map pins 18 local runtime files only: external
Nerfstudio, gsplat, VGGT, Python environment, data and model files still need
master source/input locks. The launcher authority is deliberately excluded from
the spec to avoid a receipt/spec/source hash cycle, and must instead be pinned
independently in the master CPU release and actual submitted job script.

The final serial CPU suite passed 41 tests, including four-arm teacher/route/
resource mocks, parent-to-child startup/accounting mocks, same-directory and
negative source/signature checks, disabled-release checks, task/lease controls,
and local process timeout checks. The tested actual provider still uses fake
data in composition tests. The final local parent-death simulation observed the
direct child ABSENT, but the earlier combined snapshot recorded one unexplained
five-second visibility failure and a procfs race, preserved in
`WATCHDOG_CPU_FAILURES.md`. A grandchild survived simulated watchdog-parent
death until explicit test cleanup. Slurm cgroup cleanup is not established.

CPU byte audit job 22612736, independently audited by master, completed 0:0;
its result reports 172 t02 and 512 t04 file references verified. The unified
catalog loader successfully parsed the resulting source-locked catalogs with
85 and 255 fitting stems, without executing a model. This checks catalog
structure/provenance, not the real trainer's camera mapping or resident teacher
weights. Stat locks include device/inode and may fail closed across mount/node
differences; do not silently relax them. Historical cached-token extraction
still lacks an independent teacher-weight hash; in matched-GT mode cached tokens
are a branch gate, while targets are computed live.

Execution remains blocked by unset `MASTER_RELEASE_RECEIPT_SHA256`,
`PROVIDER_IMPLEMENTATION_READY=False`, and `PROBE_IMPLEMENTATION_READY=False`.
The child GPU partition must match the master-frozen `partition_exact`, accepting
only `gpu` or `gpu-rivanna`; the actual GPU-side value and A6000 hardware have
not been observed. No scientific array or GPU job is released by this snapshot.

An acyclic master procedure, if all scientific/CPU gates pass, is: (1) freeze
this source snapshot, complete external runtime/environment/input and catalog
hashes and exact correctness task/analysis/budget rules; (2) write a separate
master B1 PASS decision before any correctness work; (3) establish a held,
throttle-2 correctness array and complete project registry without launching
tasks, obtain its scheduler identity and freeze the job-specific spec/budget;
(4) issue the operational correctness-only receipt referencing the final spec
and B1 decision; (5) independently pin that receipt in a master-reviewed
launcher authority and pin the authority plus submitted job script outside the
spec, avoiding a hash cycle; (6) release only after queue/accounting, caps and
master review. This is a prospective sequence, not authorization to prequeue
unopened scientific phases. The exact Slurm held-array and authority procedure
must itself be verified against the cluster and master instructions.

Remaining before a real B2 correctness probe: master review and freeze of the
full B2/B3 source/input/config/row/spec/tolerance/contrast locks and provisional
B4/B5 recipes; complete teacher/context/exposure and calibration-view locks;
fixed six external scene/split identities; and a written B1 PASS. Detailed
external-scene loader/camera/mask/exposure checks remain at the amended pre-B4
gate. Provider/probe readiness changes require a new reviewed source version.

After B1 PASS, actual correctness still must verify real checkpoint/optimizer/
RNG/camera restore and native first RGB/loss, real fitting camera/guide and
VGGT loading, full-loss gradients/ADC/visibility/scaler parity, native N and
wrapper Z controls, and scheduler allocation/accounting. This probe only covers
the four map-off C arms at step 1001; CS, map-on and a real growth-event/later-
population timing probe require separate gated checks. Its heavily instrumented
iteration timing is not a full-fit estimate. Actual Slurm array throttling,
GPU TRES, A6000 identity, cgroup teardown and parent-death cleanup are untested.
Global two-GPU limits depend on a complete master-audited project inventory and
Slurm throttle, not just cooperative locks. Slurm `sacct -X` terminal accounting
must charge whole allocations, including startup, failure and teardown.

No GPU work, scientific fit, held-out evaluation, new job submission or phase
release was performed by this worker.
