# Paper table — nested 90% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 13.19 ± 2.36 | 0.347 ± 0.100 | 0.835 ± 0.093 | 0.615 ± 0.129 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 22.73 ± 3.23 | 0.652 ± 0.127 | 0.499 ± 0.177 | 0.220 ± 0.236 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 15.61 ± 1.83 | 0.425 ± 0.102 | 0.691 ± 0.109 | 0.376 ± 0.171 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 23.07 ± 2.20 | 0.701 ± 0.086 | 0.356 ± 0.097 | 0.056 ± 0.041 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 12.38 ± 1.90 | 0.351 ± 0.101 | 0.843 ± 0.089 | 0.667 ± 0.122 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 20.63 ± 3.33 | 0.584 ± 0.137 | 0.577 ± 0.194 | 0.244 ± 0.144 |
