# Controlled paper execution — current audit28 October2026

## Current state — 28 October2026 UTC

The current effective cohort is complete: **216/216 metric cells on NVIDIA RTX A6000**, with true renderer seeds 42/43/44 (72 fits each). The harmonization preserves 111 existing A6000 results and repeats 105 other-GPU cells selected solely by recorded GPU identity. All finite metrics, metric/configuration hashes, per-cell pinned source hashes and all 216 executed control records pass. Training array 22092492 completed; the corrected versioned collector **22102322 completed 0:0**. Its predecessor failed because it assumed one generic runner hash for the 36 special empty-validation cells; the corrected collector honors the already-pinned per-cell source hashes without modifying training or metrics.

Current inputs are `/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/effective_manifest.json` and `collection_recovery_v1/results/{summary,common_support,per_image}.csv`, with `controls_verified.json`. The historical mixed-GPU results and all prior manifests, pilot exports and PDF/source artifacts remain preserved; the new build records SHA-256 identities.

The [current all-A6000 working PDF](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_harmonized_20261028/manuscript_working.pdf) reports conditional/full-target results beside six-method common support, all-budget metrics, and descriptive renderer contrasts: Splatfacto wins 100/108 matched common-target DreamSim comparisons; all eight reversals are t04 renderer-held-out. The prior [mixed-hardware working PDF](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_working_20261028/manuscript_working.pdf) remains historical. New [blinded review panels](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/human_review_harmonized_20261028/index.html) use the new summary and exact native scored pixels: all 80 designated full-budget/seed42 targets, 364 available predictions, 116 explicit unavailable slots. No ratings or method-specific human labels are prefilled.

Scientific scope remains limited: two captures are trajectories of one campus, seeds are optimization repeats, and both renderer tracks expose calibration to target/validation RGB. Recreation fits those images; heldout excludes them only from renderer fitting. COLMAP supplies 8/10 and 3/30 designated targets while WRIVA/VGGT supply 10/10 and 30/30; selective conditional quality cannot establish best overall coverage. Fixed native 30,000-update recipes and one training GPU model do not establish equal convergence, eliminate CUDA trajectory variation, or balance calibration-estimation hardware. Human verification, author metadata and author review remain pending. This is a working diagnostic case study; no release or external upload is performed.

## Historical inspection and recovery — 27 October 2026

The first batch finished on20October:90 complete Nerfacto cells,90 Splatfacto
launch failures,36 t04 COLMAP cells skipped. Inspection on27October found no
study jobs still running. All90 completed metric files and saved configuration
hashes were independently checked. The previous automatic collection had
recorded failures; it had not repaired them.

The90 Splatfacto failures have the same cause: the production wrapper did not
prepend the Conda environment's native executables to PATH, so the wrong Ninja
wrapper failed under disabled user-site packages. Smoke and batch environments
had differed. The36 t04 skips were also overly strict launch logic: COLMAP has
three scoring cameras at each budget but no validation cameras; native
Nerfstudio supports empty validation at a fixed final checkpoint.

Recovery preserves all90 successes and all historical failures. The exact
batch-environment700-step Splatfacto test now passed metrics, reference-pixel,
initialization and refinement checks. Its two full canaries run as22068653,
followed by verification22068654 and88 remaining cells22068655. Empty-validation
recovery has700-step smoke22068820, verification22069061, full canaries22069062,
verification22069063 and34 remaining cells22069064. All use `ml_at_uva` and
failed verification blocks subsequent execution.

Combined finalizer22069078 follows both recovery chains and guards, overlays
only the126 unsuccessful/skipped attempts into a new effective216-cell
manifest, preserves original successful results, audits controls, generates
canonical panels and recompiles the working paper. Current receipts are
`splat_recovery_submissions_20261027.json`,
`t04_empty_val_recovery_execution_20261027.json`, and
`recovery_collection_20261027.json`.

See [current quantitative assessment](results_v2/assessment_20261027/REPORT.md),
[independent verification](results_v2/assessment_20261027/INDEPENDENT_ASSESSMENT.md),
and [calibration/empty-validation assessment](results_v2/assessment_20261027_calibration.md).
No full Splatfacto production result existed at the time of this update, so
the intended3×2 representation claim remains untested. Older entries below
describe preparation and the original submission state.

Current scientific status: **working manuscript; controlled measurements in progress**.
Author information is intentionally pending. No paper has been uploaded.

## Account migration

At the user's request, all active paper-study jobs under `torrey-group` were
cancelled and the remaining workflow was resubmitted under **`ml_at_uva`**.
Five completed calibration runs and the completed native backend build were
preserved. The interrupted t04/75 COLMAP output was archived before restart.
The cancelled smoke tests restart with new job/output identities.

Current jobs: COLMAP21607332; VGGT21607333/21607334/21607335;
conditional recovery21607336/21607337; calibration collector21607338;
two-renderer smoke21607339; verifier21607340; production launcher21607341;
verification failure guard21607342. The launcher explicitly forwards
`--account ml_at_uva` to all future training arrays and their finalizer.
`account_migration_latest.json` records cancellation, preservation, new job
identities, and archived old receipts. Earlier job numbers below are historical.

## Completed preparation

- Audited the old results; retained them as historical pipeline pilots.
- Created canonical, once-undistorted lossless RGB for t02/t04 with common camera normalization.
- Built and checked 12 geometry-distributed nested packs: two captures × two renderer tracks × three budgets.
- Defined reconstruction as training on the fixed scored/validation views, and paired held-out rendering on the same targets/calibration without those images in renderer training.
- Implemented common renderer settings, exact GT-pixel assertions, explicit Gaussian initialization, pinned primary metric, actual backend checks, and hashed provenance.
- Compiled a portable working manuscript with citations and figures.
- Prepared six blinded pilot panels and blank human ratings. No human labels have yet been supplied.

## Study and batch execution

`experiment_manifest_v2.json` contains **216 planned training cells**:
t02/t04 × reconstruction/heldout × 100/90/75 × WRIVA/COLMAP/VGGT ×
Nerfacto/Splatfacto × seeds42/43/44. Both captures are from the JHU-APL site;
this is not independent-site replication.

The original larger downloads are no longer present in searched storage.
Recovery information and independently located site candidates are in
`scene_inventory_v2.json` and `spatial_split_protocol_v2.md`. Replacement
official archives require a fresh authenticated DataPort download.

At the last interactive check, all three fresh t02 COLMAP budgets completed:
registered counts97/100,87/92,74/79; **8/10 designated scoring views** each.
t04 COLMAP is still running and VGGT is queued. These are calibration results,
not final rendering measurements.

The following receipts are authoritative for current job identities:

- `calibration_submissions_v2.json`: CPU calibration21606511; primary VGGT21606705/21606706/21606712; bounded resource recovery21606890/21606891; calibration collector21606772.
- `production_launcher_v2.json`: launcher21606895 depends on verified integration job21606885, which follows two-renderer smoke21606516 and native-backend build21606769.
- `training_submissions_v2.json`: written automatically only when the verified launcher actually submits the three72-cell training arrays. Its absence means the full arrays have not been submitted yet.

Production execution is gated on a real native Nerfacto/Splatfacto smoke with
all four metrics and identical target pixels. Failure guards write structured
failure records and cancel the dependent launcher. No heavy matrix is launched
on a failed smoke or an unverified source revision. Queued jobs continue
independently of the current interactive VSCode allocation, which is scheduled
to expire at17:26EDT and could not be extended by this account.

COLMAP/VGGT variants preserve canonical RGB and report registration coverage.
A resource-only VGGT retry preserves the first attempt and selects a successful
new output through `recovery_pointer.json`; source/code errors are not silently
retried or counted as zero image quality.

After training arrays terminate, the batch finalizer collects native/common
support metrics and paired contrasts, audits saved renderer controls and seed
initialization, refreshes calibration disagreements, creates canonical human
panels from actual image pairs, and recompiles the working manuscript. It does
not supply human ratings, infer author identities, or upload a publication.

## Follow-up inspection

```bash
squeue -u qzf7nj
cat papers/paper1/production_launcher_v2.json
cat papers/paper1/training_submissions_v2.json
cat papers/paper1/results_v2/collection_status.json
```

Runtime logs and failure/status JSON files are under
`/scratch/qzf7nj/wriva/paper1_v2/`. Publication artifacts and review pages are
under `/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/`.
Actual completion is determined by these artifacts, not by the planned cell
count. Human verification and author metadata remain outstanding.
