# Interim observations

Updated 2026-10-27T21:45:46.933898+00:00

| Option | DreamSim | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| frozen | 0.06367354 | 23.13353500 | 0.72205389 | 0.33630565 |
| native | 0.06854084 | 23.11073341 | 0.71967206 | 0.33730653 |
| VGGT | 0.06870369 | 23.09446716 | 0.71937917 | 0.33690315 |

The bounded multi-layer VGGT term is stable but does not improve mean DreamSim over native or the frozen base. All 300 steps obey the 0.1 RGB-gradient budget. The raw feature/photo gradient ratio ranges from 11.92 to 1655.57, with median 25.42. Gradient magnitude normalization and bounding are necessary stability controls here, but do not establish a useful perceptual prior.

WD-R and the predeclared combination remain to be assessed. No reporting-test scoring, held-out claim, positive method claim, or gate relaxation.
