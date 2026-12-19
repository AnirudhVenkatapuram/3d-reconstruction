# Candidate independent scene

A t04 native Splatfacto step29999 checkpoint exists (911,036,242 bytes):
`/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl/gs_t04_nested_tit/unnamed/splatfacto/2026-09-13_143854/nerfstudio_models/step-000029999.ckpt`.

Its saved config has dataparser.data set to an empty Path, so it is not ready for direct evaluation from the workspace. Before use, establish the original image/pose pack provenance, create a separate config with an explicit correct pack path, verify base scoring and frozen/native rendering parity, and preserve all original reconstruction view overlaps. Its renderer settings otherwise match the current pilot (camera optimizer off, no bilateral grid, SH3, classic rasterizer, downscale4, no scale regularization). Do not infer valid source-data association just from the output directory name. No new scene GPU jobs are submitted before the initial footprint evidence warrants them.


## Provenance established; runtime audit queued

Historical completed Slurm array task19829002_3 ran on udc-an38-33 starting2026-09-13T14:38:36 with PACK100 equal to this t04 pack and SPLAT_TAG=gs_t04_nested_tit. The preserved script case3 calls train_splatfacto PACK100, changes directory to that pack, and trains with --data . . This agrees with the saved model timestamp/node. Evidence is pinned in20261019_diffuse_replication/t04_historical_sacct.txt and historical_training_script.slurm. A separate config changes only dataparser.data from relative . to the resolved pack. It still points evaluation at the original checkpoint directory.

GPU baseline job21602221 must independently reproduce saved dataparser transform/scale and native renderer parity, validate all original split image lists/counts, then score both splits. All nine t04 continuation branches depend on its success. No valid t04 quality result yet; no original image lists or training overlaps were modified.


Runtime provenance/base audit21602221 completed0:0. Transform/scale errors are exactly0; maximum native/render RGB error1.1921e-6 across six views. All nine t04 training branches and the report completed successfully. Candidate7 mean validation0.2115880 versus position-fixed0.2127794; it passes all original t04 per-view gates. The overall replication still fails its t02 robustness criterion. See20261019_diffuse_replication/CONCLUSION.md.
