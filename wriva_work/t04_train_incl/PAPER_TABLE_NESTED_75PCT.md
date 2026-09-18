# Paper table — nested 75% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 14.20 ± 1.83 | 0.360 ± 0.099 | 0.802 ± 0.084 | 0.598 ± 0.119 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 22.73 ± 3.36 | 0.673 ± 0.128 | 0.461 ± 0.179 | 0.184 ± 0.219 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 15.19 ± 2.34 | 0.410 ± 0.108 | 0.709 ± 0.087 | 0.387 ± 0.195 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 24.86 ± 2.04 | 0.749 ± 0.080 | 0.302 ± 0.094 | 0.033 ± 0.028 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 12.94 ± 1.81 | 0.336 ± 0.098 | 0.840 ± 0.087 | 0.684 ± 0.100 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 19.08 ± 2.96 | 0.552 ± 0.129 | 0.639 ± 0.188 | 0.374 ± 0.179 |
