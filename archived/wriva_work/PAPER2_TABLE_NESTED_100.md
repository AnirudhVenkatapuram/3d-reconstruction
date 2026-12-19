# Paper 2 FSGR ablations — nested_100

Primary metric: **DreamSim** ↓ (`open_clip_vitb32`). Same WRIVA poses for all rows.

| Variant | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|---------|--------|--------|--------|---------|------------|
| A0_splatfacto | Splatfacto baseline | 14.23 | 0.307 | 0.554 | 0.403 ± 0.174 |
| A1_sal_l1 | Saliency-weighted L1 only | 13.76 | 0.282 | 0.573 | 0.400 ± 0.239 |
| A2_densify | Saliency densification only | 12.82 | 0.263 | 0.634 | 0.491 ± 0.194 |
| A3_perceptual | VGGT perceptual only | 14.13 | 0.296 | 0.575 | 0.381 ± 0.214 |
| A4_full | Full FSGR | 12.61 | 0.273 | 0.666 | 0.530 ± 0.221 |
