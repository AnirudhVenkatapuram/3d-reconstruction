# Meeting brief — WRIVA reconstruction comparison (~30 min)

Plain-language overview for your colleague. No internal codenames.

---

## One-sentence pitch

We compare **standard** novel-view pipelines on **one real outdoor WRIVA building**, using a **fixed evaluation setup** (same 10 held-out test photos for every method), and document **where and why** each pipeline fails—not who wins a leaderboard.

---

## What was confusing in early drafts (and the fix)

**Old framing:** WRIVA poses + NeRF vs VGGT bundle + COLMAP + 3DGS.

That mixed two things at once:
1. **Where camera poses come from** (WRIVA export vs COLMAP vs VGGT)
2. **How views are synthesized** (NeRF vs 3D Gaussian Splatting)

**Fix:** a **7-row table** that separates pose source and renderer:

| Row | Method | Pose source | View synthesis |
|-----|--------|-------------|----------------|
| 1 | WRIVA + NeRF | Dataset export | Nerfacto |
| 2 | WRIVA + 3DGS | Dataset export | Splatfacto |
| 3 | COLMAP + NeRF | COLMAP SfM (train-only) | Nerfacto |
| 4 | COLMAP + 3DGS | COLMAP SfM (train-only) | Splatfacto |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto |
| 7 | FSGR | WRIVA poses + VGGT **features** | Feature-steered splat |

Row 7 is **not** “VGGT poses”—VGGT only guides **training** via a feature cache; cameras still come from WRIVA.

**Note on legacy COLMAP+VGGT runs:** older splat jobs ran COLMAP on **all** images (including test) and used **different** test splits. Those numbers are **not** in the main table.

---

## Fixed evaluation setup (what we built)

- **One scene:** WRIVA Johns Hopkins APL building (public IEEE DataPort data).
- **Fixed splits:** 85 train / 5 val / 10 test at full capture; 64 train / **same** val / **same** test at 75% capture.
- **Same 10 test photos** for every method: `image_000091` through `image_000100`.
- **Metrics:** PSNR, SSIM, LPIPS on held-out test renders vs ground-truth photos.

---

## Current results (100% training capture)

| Row | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Status |
|-----|--------|--------|--------|---------|------------|--------|
| 1 | WRIVA + NeRF | **15.63** ± 1.91 | 0.315 | 0.729 | 0.346* | measured (DS partial) |
| 2 | WRIVA + 3DGS | 14.12 ± 3.39 | 0.324 | **0.556** | 0.467* | measured (DS partial) |
| 3 | COLMAP + NeRF | 11.45 ± 1.94 | 0.271 | 0.866 | 0.674 | measured |
| 4 | COLMAP + 3DGS | 11.04 ± 1.19 | 0.213 | 0.791 | 0.683 | measured |
| 5 | VGGT + NeRF | 15.57 ± 1.57 | **0.333** | 0.692 | **0.335** | measured |
| 6 | VGGT + 3DGS | 14.21 ± 2.25 | 0.294 | 0.614 | 0.378 | measured |
| 7 | FSGR | 12.66 ± 2.70 | 0.293 | 0.649 | 0.560 | measured |

**Takeaway on rows 1–2:** NeRF scores higher **PSNR** on average; splatting scores lower **LPIPS** (often tracks perceptual sharpness). Neither metric tells the full story—see failure examples below.

**Takeaway on row 7:** FSGR underperforms baseline splat on this scene—worth reporting honestly.

---

## Qualitative failures (publishable thread)

Tags and severity ratings on GT|prediction composites. Examples to show on screen:

### Shared hard views (all methods struggle)

Stems **`image_000093`, `image_000095`, `image_000096`** appear in the worst-5 PSNR list for **all four** WRIVA-pose runs (NeRF and splat, 100% and 75%).

- **`image_000095`:** extreme difficulty across pipelines—good opening slide for “metrics hide local failure.”
- Renders: `.../metrics_eval_locked_v2_explicit_split/renders_*_11586729/` on the locked 100% pack.

### NeRF vs splat **failure style** (same stem, different look)

- **NeRF (row 1):** low-frequency blur, mushy facades (`blur`, `opacity_artifacts`).
- **Splat (row 2):** shard-like Gaussians, high-contrast floaters on asphalt (`floaters`, `opacity_artifacts`).

Use **`image_000099`** or **`image_000083`** for side-by-side GT|pred panels (see `FIGURE_PLAN.md` panels A–D).

### Mild vs catastrophic

- **Mild (severity 1):** not everything fails—e.g. `image_000037` (splat 75% legacy stills).
- **Catastrophic (severity 3):** dense floaters despite reasonable aggregate scores.

---

## Suggested 30-minute agenda

1. **Fixed evaluation** — why same 10 test photos matter (2 min)
2. **7-row table** — status and pose×renderer design (5 min)
3. **Failure taxonomy** — 3–4 GT|pred examples with tags (10 min)
4. **PSNR vs LPIPS** — NeRF vs splat tradeoff on same stems (5 min)
5. **Next steps** — arXiv/workshop, more scenes, 75% for all pose sources (8 min)

---

## Honest limitations

- **One outdoor scene** (WRIVA APL pack)—not a benchmark leaderboard.
- **Standard Nerfstudio recipes** (Nerfacto, Splatfacto)—not tuned SOTA.
- **COLMAP rows** use train-only SfM + register val/test (no test points in init cloud).
- **Capture stress (75%)** fully paired for WRIVA rows 1–2; FSGR 75% and other pose sources at 75% are follow-up work.

---

## Reproduce / audit

```bash
# Regenerate Table 1 after GPU jobs finish
python wriva_work/scripts/aggregate_paper_table.py

# 7-bar figure (measured rows only)
python wriva_work/scripts/plot_locked_v2_figures.py --paper-matrix

# Submit remaining GPU work
bash wriva_work/scripts/submit_paper_matrix_pipeline.sh
```

Artifact paths: `wriva_work/METRICS_LOCKED_V2.md`, `wriva_work/PAPER_TABLE_7ROW.md` (after aggregation).
