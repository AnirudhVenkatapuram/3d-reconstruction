# Paper table — nested 100% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 15.65 ± 2.21 | 0.322 ± 0.061 | 0.700 ± 0.068 | 0.288 ± 0.089 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 23.56 ± 2.81 | 0.755 ± 0.088 | 0.293 ± 0.134 | 0.102 ± 0.110 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 15.61 ± 1.96 | 0.340 ± 0.070 | 0.704 ± 0.078 | 0.287 ± 0.098 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 21.01 ± 2.91 | 0.656 ± 0.087 | 0.369 ± 0.085 | 0.113 ± 0.113 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 16.75 ± 1.28 | 0.357 ± 0.067 | 0.659 ± 0.081 | 0.235 ± 0.101 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 21.39 ± 2.46 | 0.653 ± 0.079 | 0.355 ± 0.080 | 0.084 ± 0.098 |
