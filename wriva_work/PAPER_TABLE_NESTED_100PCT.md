# Paper table — nested 100% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 15.30 ± 1.74 | 0.313 ± 0.063 | 0.718 ± 0.088 | 0.359 ± 0.122 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 14.23 ± 2.67 | 0.307 ± 0.098 | 0.554 ± 0.125 | 0.403 ± 0.174 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 15.03 ± 1.95 | 0.340 ± 0.075 | 0.706 ± 0.085 | 0.334 ± 0.088 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 14.88 ± 1.63 | 0.319 ± 0.067 | 0.567 ± 0.082 | 0.276 ± 0.102 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.78 ± 1.27 | 0.328 ± 0.066 | 0.706 ± 0.096 | 0.351 ± 0.112 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 14.78 ± 1.98 | 0.298 ± 0.070 | 0.568 ± 0.082 | 0.291 ± 0.152 |
