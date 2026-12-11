# Paper 2 FSGR ablations — interleaved

Primary metric: **DreamSim** ↓ (`open_clip_vitb32`). Same WRIVA poses for all rows.

| Variant | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|---------|--------|--------|--------|---------|------------|
| A0_splatfacto | Splatfacto baseline | 13.26 | 0.264 | 0.535 | 0.359 ± 0.168 |
| A1_sal_l1 | Saliency-weighted L1 only | 13.99 | 0.258 | 0.510 | 0.312 ± 0.165 |
| A2_densify | Saliency densification only | 13.56 | 0.256 | 0.526 | 0.328 ± 0.195 |
| A3_perceptual | VGGT perceptual only | 13.86 | 0.267 | 0.517 | 0.332 ± 0.177 |
| A4_full | Full FSGR | 12.92 | 0.253 | 0.549 | 0.339 ± 0.198 |
