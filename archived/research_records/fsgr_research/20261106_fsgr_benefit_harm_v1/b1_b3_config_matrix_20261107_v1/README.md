# B3 CPU configuration matrix audit — prepared, not submitted

Owner `/root/data_teacher`, 7 November 2026. Status **CPU AUDIT PREPARED; NO
JOB, GPU, TRAINER SETUP OR RELEASE**. This new isolated package does not edit
the finalized B3 driver or other candidate artifacts.

`audit.slurm` requests one CPU/8 GB under `ml_at_uva` on `standard`, hides CUDA,
checks the package's hash lock, and runs `matrix.py`. The matrix uses a fresh
process for each of 40 planned B3 combinations: t02/t04 × seed 42/43 × five
C arms × aligned/shifted. Every row's identity, return code, stdout/stderr,
timeout partial output or exception is retained. It writes an exclusive
job-ID-specific result and fails the overall audit if any row is missing or
fails. Master must check queue/accounting, resources and source lock before
submission; this worker has not submitted it.

Each row checks all pinned candidate sources and imports the exact B3 driver,
prior B2 configuration inspector and route selector by explicit file path.
It asks the B3 driver's **hard-blocked** `prepare_config` to use the actual
source-pinned B2 constructor; no trainer instance is constructed or set up,
and checkpoint/sidecar files are hashed but not deserialized. The B2 base
config's `FsgrModel` target/source, input paths, matched-GT feature settings,
native map-off starting lambda, zero algorithmic count cap and CPU receipt
are checked. CS must use C11 only as the combined-objective base and must
retain CS as the B3 route identity.

The audit separately constructs a CPU `DefaultStrategy` from the observed
config fields and recorded train count, then applies the candidate's source-
pinned strategy switch to inspect synthetic `FeatureSteeredStrategy` class,
0.25 map coefficient, zero algorithmic cap and absgrad. It also exercises the
route contract on small synthetic vectors, including the CS visible-candidate
global scale factor. These are **stand-in config/selector checks**, not proof
that the real restored trainer installed the strategy, route, map, teacher,
geometry or 5M resource guard. The map context is recorded from the frozen-
candidate draft; source hashes do not prove actual resize/shift behavior.

Five synthetic CPU tests passed: all 40 fake configurations and route labels,
CS base/context mismatch, nonzero algorithmic cap, source pin tampering, and
preservation of an errored and a timed-out row. `bash -n audit.slurm` and Python
compilation passed. These fixture tests did not run the 40 actual constructors;
that is the prepared CPU Slurm audit's purpose.

Even a future matrix PASS is not B1 PASS or B3 release. Actual data/teacher/
camera/geometry binding, full state restoration, live CUDA raster gradients,
callback/resource behavior, half-map manipulation, representative runtime and
scientific gates remain open. B3 inputs, per-row release hashes and master
decision remain unset. `SPEC.json` pins the reviewed source files; source
changes must produce a new audit version rather than silently reuse this one.
