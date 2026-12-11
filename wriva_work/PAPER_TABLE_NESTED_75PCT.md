# Paper table — nested 75% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 14.45 ± 1.97 | 0.297 ± 0.066 | 0.751 ± 0.090 | 0.404 ± 0.163 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 13.79 ± 3.17 | 0.277 ± 0.102 | 0.554 ± 0.151 | 0.383 ± 0.215 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 15.18 ± 1.42 | 0.345 ± 0.074 | 0.682 ± 0.089 | 0.336 ± 0.098 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 14.32 ± 1.15 | 0.295 ± 0.080 | 0.586 ± 0.082 | 0.330 ± 0.115 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 14.92 ± 1.74 | 0.307 ± 0.064 | 0.710 ± 0.086 | 0.356 ± 0.165 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 14.41 ± 1.72 | 0.273 ± 0.069 | 0.586 ± 0.110 | 0.300 ± 0.129 |
