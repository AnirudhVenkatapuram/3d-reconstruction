# Paper table — nested 90% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 14.49 ± 1.99 | 0.301 ± 0.066 | 0.755 ± 0.105 | 0.407 ± 0.169 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 13.72 ± 3.09 | 0.285 ± 0.096 | 0.590 ± 0.166 | 0.416 ± 0.204 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 14.83 ± 1.88 | 0.335 ± 0.072 | 0.720 ± 0.091 | 0.333 ± 0.095 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 14.14 ± 1.41 | 0.297 ± 0.068 | 0.575 ± 0.049 | 0.296 ± 0.093 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.09 ± 1.67 | 0.324 ± 0.067 | 0.715 ± 0.090 | 0.358 ± 0.142 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 14.14 ± 2.68 | 0.274 ± 0.074 | 0.601 ± 0.164 | 0.314 ± 0.161 |
