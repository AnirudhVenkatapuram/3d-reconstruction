# Paper table — nested 90% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 15.67 ± 2.66 | 0.324 ± 0.068 | 0.718 ± 0.089 | 0.302 ± 0.137 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 24.20 ± 2.95 | 0.786 ± 0.101 | 0.263 ± 0.155 | 0.109 ± 0.112 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 15.87 ± 1.82 | 0.345 ± 0.076 | 0.702 ± 0.079 | 0.290 ± 0.101 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 20.76 ± 2.65 | 0.651 ± 0.069 | 0.387 ± 0.089 | 0.120 ± 0.117 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 15.88 ± 1.64 | 0.330 ± 0.067 | 0.693 ± 0.083 | 0.288 ± 0.108 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 20.63 ± 1.97 | 0.639 ± 0.088 | 0.365 ± 0.094 | 0.101 ± 0.101 |
