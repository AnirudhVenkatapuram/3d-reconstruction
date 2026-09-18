# Paper table — nested 100% train (locked val/test)

Nested capture budget: **identical** val/test stems; only training-pool size changes.
Primary metric: **DreamSim** (open_clip_vitb32). Factorial core is 3×2 (FSGR appendix if present).
Cells are **mean ± std** over the locked test set (from aggregate `*_std` or per_image).

| Row | Method | Pose | Renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|-----|--------|------|----------|--------|--------|---------|------------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto | 14.45 ± 1.96 | 0.376 ± 0.100 | 0.811 ± 0.095 | 0.596 ± 0.132 |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto | 22.80 ± 3.15 | 0.649 ± 0.135 | 0.502 ± 0.183 | 0.217 ± 0.205 |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto | 16.23 ± 2.37 | 0.421 ± 0.102 | 0.686 ± 0.109 | 0.326 ± 0.155 |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto | 23.09 ± 2.24 | 0.688 ± 0.082 | 0.379 ± 0.097 | 0.067 ± 0.048 |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto | 12.83 ± 1.98 | 0.345 ± 0.097 | 0.844 ± 0.089 | 0.687 ± 0.097 |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto | 19.42 ± 2.72 | 0.537 ± 0.127 | 0.669 ± 0.170 | 0.401 ± 0.187 |
