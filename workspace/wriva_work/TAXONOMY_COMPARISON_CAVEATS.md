# Taxonomy: cross-pipeline comparison caveats

This document addresses **confounded comparisons** when the same `image_stem` appears under **different capture budgets** or **different pipelines** without matching training data.

---

## The problem

Comparing **nerfacto (75% pack)** to **splatfacto (100% pack)** on the **same stem** (e.g. `image_000083`) **confounds**:

1. **Architecture** (NeRF vs 3DGS), and  
2. **Training capture budget** (75% subset vs 100% subset).

A failure on that stem cannot be attributed to “NeRF vs splat” alone; **capture** differs.

---

## Stem intersections (this project)

| Comparison | Shared test stems (example) | Valid for “fair” architecture comparison? |
|------------|----------------------------|-------------------------------------------|
| **nerfacto 75%** vs **splatfacto 75%** | **`image_000016`** only (single stem in both test splits) | **Yes** — same nominal capture fraction (75%), same stem. Still one scene / different preprocessing (pack vs VGGT bundle). |
| **nerfacto 75%** vs **splatfacto 100%** | **`image_000033`, `image_000083`, `image_000099`** | **No** — confounded by 75% vs 100% capture. Use **only** as illustrative side-by-side, with explicit caveat. |
| **splatfacto 100%** vs **splatfacto 75%** | **`image_000001`** only (paired CSV) | **Partially** — same architecture; **unpaired** test sets except this stem; see `paired_splatfacto_100_vs_75_stems.csv`. |

### Protocol v2 — locked `nerfstudio-data` packs (explicit eval, job 11586729)

| Comparison | Shared test stems | Valid for “fair” architecture + capture comparison? |
|------------|-------------------|------------------------------------------------------|
| **nerfacto 100%** vs **nerfacto 75%** | **10** (`image_000091`–`image_000100`) | **Yes** — same test set; only train count differs. |
| **splatfacto 100%** vs **splatfacto 75%** | **10** (same stems) | **Yes** — same test set; same WRIVA poses as NeRF. |
| **nerfacto** vs **splatfacto** (same capture %) | **10** (same stems) | **Yes** for **pose-aligned** headline comparison — both on **`nerfstudio-data`**. |

The **`failure_taxonomy_template.tsv`** rows remain tied to **legacy v1** eval views and figure stills; a future pass can duplicate or migrate tags onto the **v2** stem list.

---

## How to use the TSV

- Column **`cross_pipeline_compare`** (in `failure_taxonomy_template.tsv`) encodes this per row.
- **Figures:** Prefer **matched-budget** pairs for “architecture” claims: e.g. NeRF vs splat **both 75%** on **`image_000016`**.
- **Overlap stems** in [worst_k_overlap.md](worst_k_overlap.md) (NeRF vs splat 100 worst-k) are for **where failures co-occur in stem ID**, not for causal attribution without matching budgets.

---

## Paper language (short)

> Cross-pipeline comparisons on the same stem are **only** interpreted as **architecture** differences when **capture budget and eval split** are aligned (here: **75% NeRF vs 75% splat**, **one** shared test stem). Other same-stem NeRF vs splat rows mix **75% vs 100%** capture and are shown **illustratively**, not as controlled ablations.

**Protocol v2 (Pipeline A):** Retrains + metrics **11586728 / 11586729** deliver **matching test stems** across 100% vs 75% for **nerfacto** and **splatfacto** on locked packs. **Pipeline B** (COLMAP no-leak) remains **separate**; update the TSV when tagging moves to v2 renders.
