# Practitioner takeaways (draft for paper)

Use as a **boxed summary**, **Discussion** subsection, or **checklist** in the main text or appendix.

---

## Quick checklist (what to look at first)

| Inspect | Why |
|--------|-----|
| **GT–pred composites** (full-res, same eval code as training) | Headline **PSNR** can hide **catastrophic** local failures (floaters, missing people). |
| **Per-view LPIPS** (and SSIM) alongside PSNR | High **LPIPS** often tracks “looks wrong” better than PSNR alone on **texture/specular** content. |
| **Same `image_stem` across pipelines** when possible | Same **camera** view; for **architecture** comparisons, **match capture budget**. **Protocol v2 locked packs:** **10** shared test stems for nerfacto and splatfacto (`image_000091`–`image_000100`) — see [TAXONOMY_COMPARISON_CAVEATS.md](TAXONOMY_COMPARISON_CAVEATS.md), [PRESENTATION_LOCKED_V2.md](PRESENTATION_LOCKED_V2.md). **Legacy v1:** overlap across mismatched VGGT bundles is **limited** and **illustrative** only — [PAPER_SCOPE.md](PAPER_SCOPE.md). |
| **Depth / accumulation** debug renders (if exported) | Helps separate **geometry/opacity** nonsense from **color-only** blur (Nerfstudio exports: `eval_depth_*`, `eval_accumulation_*` next to `eval_img_*`). |

---

## If you see this symptom → think about this

**Symptom → tag (from taxonomy) → practical note**

- **Shard-like noise, rainbow speckles, “floaters” in empty space** → `floaters`, `opacity_artifacts` → Common in **3DGS** when optimization leaves spurious Gaussians; check **initialization**, **learning rate**, **scene coverage**; don’t trust a single **aggregate** PSNR.
- **Large mushy blobs, parking lot / ground replaced by haze** → `opacity_artifacts`, `blur` → Often **both** pipelines struggle; check **COLMAP** quality and **camera coverage** for splatfacto path.
- **People or handheld rigs smeared or erased** → `dynamic_ghost` → **Static-scene** methods; expect failure under **casual** capture; mitigation is **masking**, **removing** dynamic frames, or **dynamic** models—not a parameter tweak.
- **Glass / reflections warped or duplicated** → `specular_glass` → **View-dependent** effects are hard; NeRF may **blur**; splatfacto may **splinter**; report **qualitative** panels.
- **Uniform softness, text illegible, “watercolor”** → `blur`, `foreground_hard` → Often **NeRF**-like over-smoothing under **this** protocol; compare to splatfacto on **same** stem if available.
- **Vignetting, rainbow edges, peripheral collapse** → `edge_depth` → Suspect **calibration / margin** issues or **optimization** edge effects; check **crop** and **eval** camera consistency.

---

## When headline metrics disagree with your eyes

1. **Sort by LPIPS** (higher = often worse perceptually) on the **same** split, not only PSNR.
2. **Read the worst-k lists** in the metrics JSON (`worst_by_metric`)—don’t only report **mean** PSNR.
3. **Inspect** the **same stem** in **both** pipelines when stems align — **v2:** [`worst_k_overlap_locked_v2_explicit.md`](worst_k_overlap_locked_v2_explicit.md) on locked packs; **legacy:** [worst_k_overlap.md](worst_k_overlap.md) (e.g. NeRF 75% vs splat 100% is **illustrative** only).
4. **100% vs 75%:** On **protocol v2 locked packs**, the **test set is identical** across budgets (paired per-view deltas on **all 10** tests). On **legacy v1** VGGT bundles, test sets **differ** — use **intersection** stems only (`paired_stems_metrics.py`).

---

## Capture stress: 100% vs 75% (splatfacto)

**What we observe (aggregate, job 11505769, `gs_outputs_colmap_v2`):**

| Bundle | Test views | PSNR (mean ± std) | SSIM | LPIPS |
|--------|------------|-------------------|------|-------|
| 100% | 13 | 14.24 ± 2.87 | 0.392 ± 0.128 | 0.528 ± 0.198 |
| 75% | 9 | 13.44 ± 2.05 | 0.297 ± 0.118 | 0.643 ± 0.138 |

**Interpretation for practitioners:** On **these** unpaired test splits, **75%** shows **lower** PSNR/SSIM and **higher** LPIPS than **100%**—consistent with **harder** reconstruction under reduced capture—but **you cannot** claim pointwise degradation on **every** view without a **shared** test set.

**Paired stem count:** Intersection of test **stems** between the two JSONs is **1** (`image_000001`). Use `wriva_work/paired_splatfacto_100_vs_75_stems.csv` for the only **paired** per-stem delta in this setup.

---

## Non-goals (remind the reader)

- **Not** a recipe to “fix” floaters in production—**taxonomy** and **regime** identification first.
- **Not** a substitute for **domain-specific** QA (lighting, safety, metrology).
