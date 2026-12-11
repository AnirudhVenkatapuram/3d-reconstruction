# Paper table — interleaved holdout = **90% train**

`--split-mode interleaved`: every ~Nth sorted frame → test (~10%), nearby → val, remainder train (~90%). Held-out stems are **not** in `train_filenames`.

Pack: `/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100_interleaved`  
DreamSim: `open_clip_vitb32` with `dreamsim==0.2.1`.

| Row | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | DS type | Status |
|-----|--------|--------|--------|---------|------------|---------|--------|
| 1 | WRIVA + NeRF | 14.87 | 0.281 | 0.709 | 0.327 | open_clip_vitb32 | ok |
| 2 | WRIVA + 3DGS | 13.26 | 0.264 | 0.535 | 0.359 | open_clip_vitb32 | ok |
| 3 | COLMAP + NeRF | 14.78 | 0.285 | 0.699 | 0.283 | open_clip_vitb32 | ok |
| 4 | COLMAP + 3DGS | 14.06 | 0.288 | 0.550 | 0.256 | open_clip_vitb32 | ok |
| 5 | VGGT + NeRF | 15.21 | 0.281 | 0.692 | 0.269 | open_clip_vitb32 | ok |
| 6 | VGGT + 3DGS | 13.47 | 0.243 | 0.621 | 0.342 | open_clip_vitb32 | ok |
| 7 | FSGR | 12.99 | 0.218 | 0.560 | 0.382 | open_clip_vitb32 | ok |

Regenerate:
```bash
python wriva_work/scripts/aggregate_split_deltas.py
```
