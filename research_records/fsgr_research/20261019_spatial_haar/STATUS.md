# Superseded implementation

See ../20261019_spatial_haar_v2/STATUS.md. The initial global gather caused severe gradient atomic contention. Its unfinished run and pending spatial jobs were cancelled; logs and supersession.json are retained. The completed calibration and dense-photo control are explicitly reused in v2. No spatial quality result motivated the implementation change.

# Spatial appearance pilot status

Slurm account: ml_at_uva. Calibration job 21571462 gates adaptation jobs 21571463–21571468. Summary job 21571469 and finite replication controller 21571471 run after their dependencies.

71 tests passed before experiment execution, including shared-field gradients, export/reload, Haar orthogonality, renderer device transfer, and validation-only replication guards. Every GPU stage verifies its frozen source hashes.

No positive spatial result is established yet. PLAN.md records the hypothesis, controls, parameter budget, quality/capacity gate, and claim limits. Source and jobs are pinned in spec.json and submission.json.

The previous matched-target guide pilot failed its expansion criterion: ../20261019_bounded_matched/RESULTS.md. Its outcomes are retained.
