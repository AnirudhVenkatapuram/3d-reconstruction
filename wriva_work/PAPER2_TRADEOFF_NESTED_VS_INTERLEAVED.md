# Paper 2 — dense (train_incl (reconstruction)) vs interleaved tradeoff (DreamSim ↓)

Δ = interleaved − dense (positive Δ means worse on missing-view topology).
Do **not** interpret interleaved as a 90% capture budget.

| Variant | Method | DreamSim train_incl | DreamSim interleaved | Δ |
|---------|--------|---------------------|----------------------|---|
| A0_splatfacto | Splatfacto baseline | 0.102 | 0.359 | 0.257 |
| A1_sal_l1 | Saliency-weighted L1 only | 0.130 | 0.312 | 0.182 |
| A2_densify | Saliency densification only | 0.161 | 0.328 | 0.166 |
| A3_perceptual | VGGT perceptual only | 0.122 | 0.332 | 0.210 |
| A4_full | Full FSGR | 0.201 | 0.339 | 0.138 |
