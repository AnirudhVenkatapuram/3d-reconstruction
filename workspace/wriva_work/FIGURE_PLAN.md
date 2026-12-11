# Figure plan (practitioner-facing regime)

**Render root (scratch):**  
`/scratch/qzf7nj/wriva/wriva_work_exports/paper_worst_stills_11511706/`

Subfolders: `renders_nerf_ds4_i30k/`, `renders_splatfacto_100pct/`, `renders_splatfacto_75pct/` — files `eval_img_NNNN.png` (GT | prediction).

---

## Protocol v2 locked packs (explicit eval — **preferred for new slides**)

**Metrics job 11586729** wrote GT–pred composites under each pack:

- `.../t02_v01_s00_input_locked_v2_100/metrics_eval_locked_v2_explicit_split/renders_*_11586729/`
- `.../t02_v01_s00_input_locked_v2_75/metrics_eval_locked_v2_explicit_split/renders_*_11586729/`

**Test stems** are always **`image_000091`–`image_000100`**. Pick the same `eval_img_*.png` index for **nerfacto vs splatfacto** at the same capture % for a **pose-aligned** architecture contrast; use **nested 100/90/75** folders for capture stress on the **same stem**. Interleaved holdout is a **topology** figure (`010`/`070`), not “90% capture.” Prefer curated panels under `$FAILURE_TAXONOMY_ROOT/{nested_100,topology_interleaved}/`.

**Paper taxonomy grid (locked v2 — use for meeting / §6.1):**

| Panel | Stem | Pipeline | Render path (100% pack) | Tag / role |
|-------|------|----------|-------------------------|------------|
| **T1** | `image_000095` | NeRF 100% | `renders_nerfacto_explicit_100pct_11586729/` | Shared hardest stem (4-way worst-k) |
| **T2** | `image_000095` | Splat 100% | `renders_splatfacto_explicit_100pct_11586729/` | Same stem — failure **style** contrast |
| **T3** | `image_000096` | NeRF 100% | same nerfacto folder | Second shared worst-k stem |
| **T4** | `image_000096` | Splat 100% | same splat folder | NeRF blur vs splat floaters |
| **T5** | `image_000093` | Any WRIVA row | either folder | Third stem in 4-way intersection |
| **T6** | `image_000099` | NeRF 100% | nerfacto renders | Peripheral / edge artifacts |

After COLMAP/VGGT rows complete, add **T7–T8**: same stem (`000095`) for `colmap_splat_explicit_*` and `vggt_splat_explicit_*` renders — tag **pose_misalignment** vs **floaters** separately ([TAG_DEFINITIONS.md](TAG_DEFINITIONS.md)).

**Slide recipe:** (1) Table 1 from [`PAPER_TABLE_7ROW.md`](PAPER_TABLE_7ROW.md). (2) Taxonomy grid T1–T4 (2×2). (3) `paper_table_7row_aggregate_bars.png` from [`plot_locked_v2_figures.py --paper-matrix`](scripts/plot_locked_v2_figures.py).

---

## Goals for the figure set

1. Show **both** pipelines on **the same stem** where useful: distinguish **illustrative** NeRF 75% vs splatfacto 100% pairs (confounded by capture budget; label as such) from **matched-budget** pairs (nerfacto 75% vs splatfacto 75% on `image_000016` — see [TAXONOMY_COMPARISON_CAVEATS.md](TAXONOMY_COMPARISON_CAVEATS.md)).
2. Show **one “mild”** success (severity 1) vs **catastrophic** failures (severity 3).
3. Avoid **only** “worst PSNR” — include **regime** diversity (blur vs floaters vs dynamic).

---

## Recommended 6 panels (editable)

| Fig | Stem | Pipeline | File | Role |
|-----|--------|----------|------|------|
| **A** | `image_000083` | NeRF 75% ds4 i30k | `renders_nerf_ds4_i30k/eval_img_0005.png` | **Worst-k overlap** stem (NeRF vs splat 100%); **not** a matched-capture A/B ([worst_k_overlap.md](worst_k_overlap.md)). |
| **B** | `image_000083` | splatfacto 100% | `renders_splatfacto_100pct/eval_img_0010.png` | Same stem: contrast **failure style** (blur vs shard-like Gaussians); **confounded** with 100% vs 75% capture. |
| **C** | `image_000099` | NeRF 75% ds4 i30k | `renders_nerf_ds4_i30k/eval_img_0006.png` | Second **worst-k overlap** stem (NeRF). |
| **D** | `image_000099` | splatfacto 100% | `renders_splatfacto_100pct/eval_img_0012.png` | Same stem, splat 100%; illustrative only for architecture. |
| **E** | `image_000037` | splatfacto 75% | `renders_splatfacto_75pct/eval_img_0003.png` | **Mild** regime (severity **1** in TSV) — “not everything fails.” |
| **F** | `image_000001` | splatfacto 75% | `renders_splatfacto_75pct/eval_img_0000.png` | **Severe** floaters; **only** stem shared between splat 100% and 75% test sets — **paired** narrative if needed. |

**Optional swap:** Replace one catastrophic panel with **dynamic** content (`image_000056` NeRF `eval_img_0003.png`) to emphasize **dynamic_ghost**.

**Optional matched-budget pair (architecture):** `image_000016` — nerfacto 75% ds4 i30k (`renders_nerf_ds4_i30k/eval_img_0000.png`) vs splatfacto 75% (`renders_splatfacto_75pct/eval_img_0001.png`). This is the **only** shared test stem between those two bundles; use for **fair** NeRF vs 3DGS contrast (still one scene; different preprocessing).

---

## Draft captions (copy into LaTeX)

**Fig. A–B (same stem `image_000083`, NeRF 75% vs splatfacto 100%).**  
GT–pred composite. **NeRF (nerfacto, ds4 i30k):** low-frequency error and reduced high-frequency detail over facade and lot (`blur` / `opacity_artifacts`). **Splatfacto 100%:** dense high-contrast shard-like primitives and discontinuous structure. **Caveat:** different training capture fractions; interpret as **qualitative regime contrast**, not a controlled architecture-only comparison.

**Fig. C–D (same stem `image_000099`).**  
Second illustrative pair; NeRF shows peripheral luminance falloff and chromatic edge structure (`edge_depth`); splatfacto shows shard-like components on asphalt and loss of fine structure in vegetation regions.

**Fig. E (`image_000037`, splatfacto 75%).**  
**Mild** regime: global layout and major structures align with GT; residual blur and texture loss (severity **1**). Use to show **operating regime** is not uniformly bad.

**Fig. F (`image_000001`, splatfacto 75%).**  
**Severe** failure despite being in the **paired** stem across 100%/75% splits—use when discussing **paired** metrics caveats.

---

## Layout notes

- Each PNG is already **side-by-side** GT | pred.
- For a **2×3** grid, label rows: **Overlap stems** (A–D), **75% regime** (E–F).
- Export at **full resolution** for PDF; downscale for supplement if needed.
