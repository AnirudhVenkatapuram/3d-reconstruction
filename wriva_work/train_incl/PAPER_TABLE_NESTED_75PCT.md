# Paper table — nested 75% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 15.84 ± 2.44 | 0.321 ± 0.066 | 0.695 ± 0.084 | 0.278 ± 0.113 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 26.15 ± 3.21 | 0.849 ± 0.080 | 0.185 ± 0.131 | 0.049 ± 0.061 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 16.04 ± 1.53 | 0.344 ± 0.080 | 0.675 ± 0.083 | 0.279 ± 0.105 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 22.93 ± 2.38 | 0.733 ± 0.093 | 0.288 ± 0.108 | 0.053 ± 0.058 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.58 ± 2.02 | 0.328 ± 0.073 | 0.692 ± 0.084 | 0.305 ± 0.169 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 22.07 ± 2.21 | 0.699 ± 0.090 | 0.312 ± 0.106 | 0.083 ± 0.098 |
