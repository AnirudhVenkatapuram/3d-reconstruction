# Diagnostic results

Validation scoring only; original reconstruction overlap remains. No held-out generalization or FSGR method claim.

| Option | DreamSim | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| results/base_validation | 0.06367354 | 23.13353500 | 0.72205389 | 0.33630565 |
| results/final_validation | 0.06390016 | 23.14961700 | 0.72210282 | 0.33594362 |

All candidate DreamSim means in this diagnostic are worse than the frozen baseline. Retain negative evidence; no advancement claim.

Backtracking accepted76.9% of attempted updates. Camera-gradient cosine with finite differences=0.99936. Gaussian hashes remain identical. PSNR/SSIM/LPIPS improve slightly but DreamSim worsens; geometry and fixed-camera RGB remain unchanged.
