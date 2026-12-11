# Paper Table 1 — 7-row factorial (100% full capture)

**100%** means train on the full image set **including** the views used for metrics (scene-reconstruction primary table).

DreamSim: `open_clip_vitb32` / `dreamsim==0.2.1`.

Related budgets:
- [`PAPER_TABLE_INTERLEAVED.md`](PAPER_TABLE_INTERLEAVED.md) — **90%** interleaved holdout
- Capture stress **75%** — see `github/jhapl-nerf/results/paper_table_75pct_wriva.csv`

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Status |
|-----|--------|------|----------|--------|--------|---------|------------|--------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 16.23 | 0.328 | 0.694 | 0.256 | ok |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 23.13 | 0.711 | 0.353 | 0.112 | ok |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 16.63 | 0.359 | 0.673 | 0.264 | ok |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 22.53 | 0.678 | 0.353 | 0.070 | ok |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.88 | 0.326 | 0.691 | 0.283 | ok |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 21.81 | 0.581 | 0.492 | 0.103 | ok |
| 7 | FSGR | WRIVA + VGGT features | FSGR | 25.64 | 0.784 | 0.276 | 0.100 | ok |

Artifacts: `.../t02_v01_s00_input_locked_v2_100_train_incl_test/metrics_eval_locked_v2_explicit_split/*_with_dreamsim_open_clip_vitb32.json`
