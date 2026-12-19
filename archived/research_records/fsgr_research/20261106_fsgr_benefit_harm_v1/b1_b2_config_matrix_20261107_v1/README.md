# B2 configuration matrix CPU audit

Owner `/root/data_teacher`, 7 November 2026. Prepared; no job submitted. This
isolated audit imports the preserved `prepare_b2.py` candidate by pinned hash,
one subprocess each for the 24 combinations of t02/t04, seeds 42/43 and arms
N/Z/C00/C10/C01/C11. It refuses visible CUDA, and calls no trainer setup,
checkpoint deserialization, renderer, optimization or training. The constructor
itself checks hashes of prefix checkpoint/sidecar and frozen source plans and
exercises only its explicitly hard-blocked setup/train method stubs.

Each row records target class and target source path/hash, config
`max_gaussians`, `densify_saliency_lambda`, feature switches/weight/target/
layer/period/resolution, feature-cache and teacher checkpoint paths, image pack,
downscale, seed, absgrad and checkpoint path. N must target actual
`SplatfactoModel`; the wrapper arms must target the pinned `FsgrModel`. For N,
wrapper-only configuration fields may be absent; they are reported as null,
not fabricated as zero. Z must have feature objective disabled and no feature
cache; all feature routes must use the frozen train-only token-cache path and
teacher path. All wrapper arms require no algorithmic `max_gaussians` cap and
zero map-off density lambda. `max_gaussians=0` does not enforce the common 5M
resource guard, which needs separate real runtime validation.

`test_row.py` passed four CPU fixtures covering correct N/Z/feature values,
incorrect cap/lambda/target, and wrong pack/cache/teacher paths. These fixtures
do not instantiate actual configs. `audit.slurm` hides CUDA, checks `LOCK.sha256`,
uses the standard CPU partition under ml_at_uva, and writes a job-ID-specific,
exclusive full row/exception receipt. The master owns scheduler inventory,
submission, accounting and interpretation; the 24-row audit repeats protected
checkpoint/source reads and should not run as sustained work on a login node.

Even a complete PASS establishes configuration identity only. It does not show
that the actual trainer is wired to these routes, that N/Z computations match,
that the 5M guard is installed, that teacher exposure or gradients are correct,
that state restores, or that GPU training fits the budget. No phase is released.
