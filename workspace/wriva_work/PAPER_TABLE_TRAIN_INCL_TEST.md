# Paper table — train-includes-test = **100% full capture**

This is the **primary 100%** protocol: eval stems remain listed in `test_filenames` / `val_filenames` for Nerfstudio splits, but those stems are **also** in `train_filenames` so the model is trained on the full capture before scoring.

Pack: `/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100_train_incl_test`  
DreamSim: `open_clip_vitb32` with `dreamsim==0.2.1`.

| Row | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | DS type | Status |
|-----|--------|--------|--------|---------|------------|---------|--------|
| 1 | WRIVA + NeRF | 16.23 | 0.328 | 0.694 | 0.256 | open_clip_vitb32 | ok |
| 2 | WRIVA + 3DGS | 23.13 | 0.711 | 0.353 | 0.112 | open_clip_vitb32 | ok |
| 3 | COLMAP + NeRF | 16.63 | 0.359 | 0.673 | 0.264 | open_clip_vitb32 | ok |
| 4 | COLMAP + 3DGS | 22.53 | 0.678 | 0.353 | 0.070 | open_clip_vitb32 | ok |
| 5 | VGGT + NeRF | 15.88 | 0.326 | 0.691 | 0.283 | open_clip_vitb32 | ok |
| 6 | VGGT + 3DGS | 21.81 | 0.581 | 0.492 | 0.103 | open_clip_vitb32 | ok |
| 7 | FSGR | 25.64 | 0.784 | 0.276 | 0.100 | open_clip_vitb32 | ok |

Regenerate:
```bash
python wriva_work/scripts/aggregate_split_deltas.py
```
