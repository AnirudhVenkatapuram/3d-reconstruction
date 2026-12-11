# Topology ablation — interleaved holdout

DreamSim type recorded per row when present (prefer `open_clip_vitb32` for WRIVA protocol).

| Row | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | DS type |
|-----|--------|--------|--------|---------|------------|---------|
| 1 | WRIVA + NeRF | 14.87 | 0.281 | 0.709 | 0.327 | open_clip_vitb32 |
| 2 | WRIVA + 3DGS | 13.26 | 0.264 | 0.535 | 0.359 | open_clip_vitb32 |
| 3 | COLMAP + NeRF | 14.78 | 0.285 | 0.699 | 0.283 | open_clip_vitb32 |
| 4 | COLMAP + 3DGS | 14.06 | 0.288 | 0.550 | 0.256 | open_clip_vitb32 |
| 5 | VGGT + NeRF | 15.21 | 0.281 | 0.692 | 0.269 | open_clip_vitb32 |
| 6 | VGGT + 3DGS | 13.47 | 0.243 | 0.621 | 0.342 | open_clip_vitb32 |
| 7 | FSGR (appendix) | 12.99 | 0.218 | 0.560 | 0.382 | open_clip_vitb32 |

