# B2 map-off 5M resource guard candidate

Owner: trainer integration worker. Date: 2026-11-07. Status: CANDIDATE_ONLY;
provider and probe remain blocked and this guard has not been installed there.

`resource_guard.py` source-pins the installed gsplat `DefaultStrategy` and
topology operations, refuses altered aliases, strategy instance/class overrides,
non-default strategy, and nonzero FSGR `max_gaussians`. For B2 map-off task IDs,
it inserts actual Nerfstudio `TrainingCallback`s before the iteration and on
both sides of the model's `AFTER_TRAIN_ITERATION` ADC callback. It wraps gsplat
duplicate/split/remove aliases and checks the live selected mask and projected
population **before** calling an operation. At >5,000,000 it writes the required
abort record through a caller-supplied sink and raises; it never changes masks,
growth thresholds or population. Counts and ordered operations are recorded
through a second caller-supplied sink. The split rule is two children replacing
one parent, so its projected net increase is the number selected.

Six CPU tests passed using actual pinned gsplat `DefaultStrategy` and actual
Nerfstudio callback objects. One callback duplicated 2 Gaussians (3→5), split
1 (5→6), then pruned 2 (6→4); boundary callbacks occurred before iteration,
before ADC, and after ADC. Test-only reduced limits demonstrate refusal before
an overflowing duplicate and before an overflowing split. A split abort can
occur *after* a valid duplicate already happened; discard that trainer and
preserve the failure. The tests also cover source/strategy override refusal,
feature strategy/count-cap refusal and installation of the existing C10 route
adapter after the guard. They do not run the actual GPU rasterizer or teacher.

Hook compatibility: install `guarded_callbacks` before `CandidateRouteAdapter`;
the guard inserts its boundary callbacks but does not replace the native ADC
callback, preserving the route adapter's callback-identity check. The guard is
strictly **map-off only**: it explicitly refuses the FSGR FeatureSteeredStrategy
used by map-on paths. It must not be used for B3–B5 map contexts without a new
audited version for their strategy and operation aliases. Full actual trainer,
teacher guard, route adapter and resource guard composition has not been run.

Frozen t02/t04 FSGR source configs declare `max_gaussians=0`; constructor scripts
do not override it. This source inference is not a 16-row constructed-value
receipt. `check_constructor_cap.py` can be used with CUDA hidden to check each
of those rows under a standard CPU Slurm allocation; this worker did not submit
or run that matrix.

Before a safe full probe provider: (1) integrate this guard in a new version,
with durable, exclusive abort/event sinks and a global single-process scope;
(2) verify each constructed B2 row's exact `max_gaussians`, strategy type,
source hashes, callback order and actual operation aliases; (3) implement
hard Slurm time and global GPU accounting, including initialization, failures
and recovery; (4) finish source/input/teacher/guide locks and complete prefix
restoration; (5) test combined teacher/route/resource callbacks on real GPU,
first at a restored state and later across a growth event. The old probe's
single instrumented step 1001 does not measure real growth cost. A 5M abort is
a resource failure, not a model-imposed count limit or scientific negative.

No GPU job, trainer setup, model fit, scoring, modification of frozen provider,
or scientific outcome was performed.
