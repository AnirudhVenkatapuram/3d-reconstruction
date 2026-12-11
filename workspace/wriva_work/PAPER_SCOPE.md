# Paper scope: capture budgets and hypotheses (v1)

This document records **decisions** from the paper-scope plan: what v1 claims, what is optional, and how to phrase **100% vs 75%** results without overstating paired comparisons.

---

## v1 contribution (primary)

**Hypothesis (non–dose-response):** Standard **NeRF** and **VGGT + COLMAP + splatfacto** pipelines exhibit **predictable failure modes** on a **real** outdoor scene (WRIVA APL pack), under a **frozen eval protocol**. The paper’s center of gravity is:

- **Operating regime** and **qualitative taxonomy** (tags, severity, figure panels).
- **Aligned metrics** (PSNR / SSIM / LPIPS) as **supporting** evidence, not a leaderboard claim.

**v1 does *not* require** a dense grid of capture percentages (80%, 85%, 90%, …). Two budgets (**100%** and **75%**) are sufficient to state that **aggregate** splatfacto test metrics move in the expected direction when capture is reduced, *provided* wording stays honest about **unpaired** test splits (see below).

---

## Capture budgets: what is in scope for v1

| Decision | Choice |
|----------|--------|
| **Minimum budgets** | **100%** and **75%** (existing packs and jobs). |
| **Extra percentages (80%, 90%, …)** | **Optional** for a future revision or appendix—not required for a coherent v1. |
| **If adding one more point later** | Prefer **one** intermediate (e.g. **90%** or **85%**) with a **reproducible** subset definition (fixed index list / seed), not ad-hoc cherry-picking. |

**When extra percentages *would* help:** You want an explicit **dose–response** claim (“quality degrades monotonically with fewer training views”) for **this** pipeline and scene. That requires clear experimental control and usually **more compute** (new COLMAP + training + metrics per point).

---

## Protocol v2 (locked packs — 2026)

**Primary path:** [`SPLIT_PROTOCOL_V2.md`](SPLIT_PROTOCOL_V2.md) + [`METRICS_LOCKED_V2.md`](METRICS_LOCKED_V2.md). Same val/test in `transforms_*.json` for `_locked_v2_100` vs `_locked_v2_75`; **explicit** `train_filenames` / `val_filenames` / `test_filenames` in merged `transforms.json` so eval matches **`transforms_test.json`**. **Slurm 11586728 / 11586729:** nerfacto + splatfacto on **`nerfstudio-data`**, **10 paired test stems** (`image_000091`–`image_000100`), aggregates in [`PRESENTATION_LOCKED_V2.md`](PRESENTATION_LOCKED_V2.md).

**Legacy:** Job **11534663** metrics used fractional eval (wrong stems) — retained only for history; do **not** cite for v2 claims.

---

## 100% vs 75%: how to phrase results (legacy v1 bundles)

**Fact (v1 VGGT bundles):** Splatfacto **test splits differ** between bundles (13 vs 9 views). The intersection of **`image_stem`** between the two metrics JSONs is **tiny** (historically **one** shared stem: `image_000001`). So:

- **Do** report **aggregate** means (and std) per split — these are the headline 100% vs 75% numbers in [PROGRESS_STATUS.md](../PROGRESS_STATUS.md).
- **Do not** imply **paired** per-view improvement/degradation across all views without restricting to **matching stems** or labeling the analysis as **unpaired aggregates**.
- **For paired claims:** Use [scripts/paired_stems_metrics.py](scripts/paired_stems_metrics.py) on the two metrics JSONs. Expect **very few** common stems; paired rows support **illustrative** deltas, not a full statistical story.

**Script (paired stems):**

```bash
python wriva_work/scripts/paired_stems_metrics.py \
  /scratch/$USER/wriva/vggt_bundles/100pct/metrics_3dgs/splatfacto_100pct_gs_outputs_colmap_v2_11505769.json \
  /scratch/$USER/wriva/vggt_bundles/75pct/metrics_3dgs/splatfacto_75pct_gs_outputs_colmap_v2_11505769.json \
  --label-a 100pct --label-b 75pct
```

---

## Optional follow-ups (explicit hypothesis only)

Add **only** if you state a clear research question:

| Optional add | Hypothesis it needs | Cost |
|--------------|---------------------|------|
| **DreamSim** (or similar) on a **few** GT–pred pairs | “LPIPS disagrees with our severity tags for stem X; we check a human-aligned metric on K pairs.” | Low–medium (deps + small run). |
| **One intermediate capture %** | “We hypothesize a monotonic trend between 100% and 75% for aggregate Y.” | High (new full pipeline run). |
| **Sparse / few-shot 3DGS method** from literature | “Method Z reduces floaters under our protocol on WRIVA.” | Very high (new method integration). |

**Default for v1:** Skip these; cite related directions in [RELATED_WORK.md](RELATED_WORK.md) as **future work** unless a reviewer forces a narrow check.

---

## Links

- Frozen checkpoints: [PAPER_PROTOCOL.md](PAPER_PROTOCOL.md)
- Literature skeleton: [RELATED_WORK.md](RELATED_WORK.md)
- Worst-stem overlap (NeRF vs 3DGS): [worst_k_overlap.md](worst_k_overlap.md)
