# Paper 2 FSGR ablations — train_incl

Primary metric: **DreamSim** ↓ (`open_clip_vitb32`). Same WRIVA poses for all rows.

| Variant | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ |
|---------|--------|--------|--------|---------|------------|
| A0_splatfacto | Splatfacto baseline | 23.56 | 0.755 | 0.293 | 0.102 ± 0.110 |
| A1_sal_l1 | Saliency-weighted L1 only | 23.24 | 0.712 | 0.362 | 0.130 ± 0.157 |
| A2_densify | Saliency densification only | 23.73 | 0.723 | 0.362 | 0.161 ± 0.185 |
| A3_perceptual | VGGT perceptual only | 23.65 | 0.734 | 0.328 | 0.122 ± 0.139 |
| A4_full | Full FSGR | 23.88 | 0.672 | 0.429 | 0.201 ± 0.217 |
