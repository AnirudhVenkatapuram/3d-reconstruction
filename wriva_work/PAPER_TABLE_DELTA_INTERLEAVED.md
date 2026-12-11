> **Not a capture-budget delta.** Contiguous vs interleaved score different test stems. Use `aggregate_nested_budget_tables.py` for nested 100/90/75.

# Delta: contiguous locked v2 vs topology_interleaved

Δ = other − contiguous. For PSNR ↑ positive Δ is better; for DreamSim ↓ negative Δ is better.

| Row | Method | PSNR cont | PSNR other | Δ PSNR | DreamSim cont | DreamSim other | Δ DreamSim |
|-----|--------|-----------|------------|--------|---------------|----------------|------------|
| 1 | WRIVA + NeRF | 14.87 | 14.87 | 0.01 | 0.392 | 0.327 | -0.065 |
| 2 | WRIVA + 3DGS | 14.26 | 13.26 | -0.99 | 0.400 | 0.359 | -0.042 |
| 3 | COLMAP + NeRF | 15.32 | 14.78 | -0.54 | 0.646 | 0.283 | -0.364 |
| 4 | COLMAP + 3DGS | 13.91 | 14.06 | 0.16 | 0.680 | 0.256 | -0.424 |
| 5 | VGGT + NeRF | 15.57 | 15.21 | -0.37 | 0.345 | 0.269 | -0.077 |
| 6 | VGGT + 3DGS | 14.21 | 13.47 | -0.73 | 0.345 | 0.342 | -0.003 |
| 7 | FSGR (appendix) | 12.66 | 12.99 | 0.33 | 0.506 | 0.382 | -0.125 |

