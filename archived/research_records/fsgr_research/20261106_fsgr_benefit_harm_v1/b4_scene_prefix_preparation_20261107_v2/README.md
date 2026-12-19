# B4 scene preparation and staged prefixes

The scene audit report is AUDIT_REPORT.md; machine-readable outputs are
AUDIT_RESULT.json and INTRINSICS_RESULT.json. AUDIT_RESULT.json checked all
registered image headers and one decoded item per split, fixed split membership,
COLMAP hashes/point count, and camera dimensions. The actual batched datamanager
probe is separate job 22650856; inspect all six outcomes before claiming it
passed. Source files and data remain untouched.

PREFIX_DRAFT_MATRIX.json lists all 12 scene/seed rows. prefix_array.slurm and
prefix_worker.py are explicitly fail-closed, not submitted. They need a new
version and an independently frozen scene/input/teacher/source spec before use.
They stage actual native step0..1000 logic, point initialization, native
checkpoint, sidecar, RNG and camera state and first-forward digest. No prefix or
GPU training has been done. User requested staging, not release. Array %12 must
never overlap other project GPUs such that the global 16-GPU limit is exceeded;
existing core44 discovery must be accounted for. B4 scientific phases remain
gated on discovery audit, exposure, calibration, restored-state GPU checks,
and prospective confirmation claim freeze. The supplied SfM is target-assisted.
