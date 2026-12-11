# Delta: contiguous locked v2 vs train-includes-test

Δ = other − contiguous. For PSNR ↑ positive Δ is better; for DreamSim ↓ negative Δ is better.

| Row | Method | PSNR cont | PSNR other | Δ PSNR | DreamSim cont | DreamSim other | Δ DreamSim |
|-----|--------|-----------|------------|--------|---------------|----------------|------------|
| 1 | WRIVA + NeRF | 14.87 | 16.23 | 1.37 | 0.392 | 0.256 | -0.136 |
| 2 | WRIVA + 3DGS | 14.26 | 23.13 | 8.87 | 0.400 | 0.112 | -0.289 |
| 3 | COLMAP + NeRF | 15.32 | 16.63 | 1.31 | 0.646 | 0.264 | -0.383 |
| 4 | COLMAP + 3DGS | 13.91 | 22.53 | 8.63 | 0.680 | 0.070 | -0.610 |
| 5 | VGGT + NeRF | 15.57 | 15.88 | 0.31 | 0.345 | 0.283 | -0.063 |
| 6 | VGGT + 3DGS | 14.21 | 21.81 | 7.61 | 0.345 | 0.103 | -0.243 |
| 7 | FSGR | 12.66 | 25.64 | 12.97 | 0.506 | 0.100 | -0.407 |

