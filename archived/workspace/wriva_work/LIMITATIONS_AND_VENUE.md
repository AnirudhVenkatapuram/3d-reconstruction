# Limitations and venue (draft)

---

## Limitations (for Discussion / Conclusion)

1. **Single scene / subset** — One processed WRIVA building slice; findings are **empirical** and may not transfer to indoor, night, or vastly different scales.
2. **Standard stacks only** — Nerfacto and splatfacto as implemented; **no** few-shot 3DGS, diffusion priors, or latest variants ([PAPER_SCOPE.md](PAPER_SCOPE.md)).
3. **100% vs 75% capture** — On **legacy VGGT** splatfacto bundles, test **sets differ**; **one** shared stem for pairwise splat 100 vs 75. On **protocol v2 locked** `nerfstudio-data` packs, test stems are **identical** (10 views); headline **aggregates** there are still **one scene** and **standard** stacks only.
4. **NeRF cross-resolution** — ds8 vs ds4 comparisons require **GT resolution** caveats ([PAPER_PROTOCOL.md](PAPER_PROTOCOL.md)).
5. **Metrics** — PSNR/SSIM/LPIPS do not capture all perceptual failures; taxonomy is **qualitative** and **partially subjective** (mitigated by consistent tags and severity scale).
6. **Dynamic content** — People and moving objects are **not** modeled; failures are expected and documented as **tags**, not “bugs” to fix.

---

## Venue guidance (short)

| Target | Length / style | Notes |
|--------|------------------|--------|
| **arXiv tech report** | Flexible; include full appendix | Good for **reproducibility** and long figure sets. |
| **Workshop** (e.g. 3DV, CVPR/ICCV workshops, applied ML) | 6–8 pages + refs common | Emphasize **practitioner** + **taxonomy**; trim Related Work. |
| **Applied / domain venue** | Varies | Stress **deployment** + **evaluation** honesty. |

**Trim strategy:** Keep **4–6** figures from [FIGURE_PLAN.md](FIGURE_PLAN.md); move **paired-stem** CSV and **full** TSV discussion to appendix.

**Suggested title pattern:** *Operating regimes and failure modes* / *aligned evaluation* / *WRIVA* — avoid “SOTA” or “novel architecture” in the title.
