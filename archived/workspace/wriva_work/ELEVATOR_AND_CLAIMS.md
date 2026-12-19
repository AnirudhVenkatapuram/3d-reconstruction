# Elevator pitch and claims ledger

Paste or adapt into the paper’s abstract, introduction, and reviewer-response notes.

---

## Elevator pitch (one paragraph)

**Audience:** Engineers and researchers who must **deploy** or **audit** standard neural novel-view pipelines on **real** captures—not chase leaderboard scores on synthetic scenes.

We study **one** public outdoor building slice from **WRIVA** (IEEE DataPort) using mainstream reconstruction stacks under a **documented eval protocol** with **the same 10 held-out test images** for every method. We report a **7-row factorial**: camera poses from **WRIVA export**, **COLMAP SfM** (train-only + registered val/test), or **VGGT feedforward**, crossed with **Nerfacto** vs **Splatfacto**, plus **FSGR** (WRIVA poses with VGGT feature steering). The contribution is **protocol + comparative failure taxonomy + practitioner guidance**—not a new NVS method or SOTA claim. Fully paired 100% vs 75% capture stress tests apply to **WRIVA-pose** rows; COLMAP/VGGT rows at 100% train are the primary table.

---

## Claims ledger

### We claim

- For the **fixed** WRIVA APL scene and **frozen** configs in [PAPER_PROTOCOL.md](PAPER_PROTOCOL.md), we document **qualitative** failure modes with **consistent** tags and **severity** ratings tied to GT–pred composites ([TAG_DEFINITIONS.md](TAG_DEFINITIONS.md), [SEVERITY_CALIBRATION.md](SEVERITY_CALIBRATION.md)).
- We compare methods under the **same** metric definitions (`run_nerf_metrics.py`) on **identical test stems** where the protocol defines them ([METRICS_LOCKED_V2.md](METRICS_LOCKED_V2.md), [PAPER_TABLE_7ROW.md](PAPER_TABLE_7ROW.md)).
- **Rows 1–2 (WRIVA poses):** Fully paired 100% vs 75% metrics on **10** shared test stems (job **11586729**).
- **Row 7 (FSGR):** WRIVA poses + VGGT **feature cache**—distinct from VGGT-pose rows 5–6; 100% metrics job **12807846**.
- **Rows 3–6:** COLMAP train-only SfM and VGGT feedforward poses exported to `nerfstudio-data` with **preserved** `test_filenames` lists—submitted via [submit_paper_matrix_pipeline.sh](scripts/submit_paper_matrix_pipeline.sh).
- Worst-stem overlap across WRIVA-pose runs: [worst_k_overlap_locked_v2_explicit.md](worst_k_overlap_locked_v2_explicit.md).
- Reproducibility: [REPRODUCIBILITY_APPENDIX.md](REPRODUCIBILITY_APPENDIX.md).

### We do not claim

- **Architecture superiority** from rows where **capture budget** or **pose source** differs without explicit labeling.
- **State-of-the-art** novel-view synthesis.
- **Generalization** beyond this documented WRIVA subset.
- That **legacy** `vggt_bundles/` metrics (different test splits) belong in Table 1.
- That FSGR row implies “VGGT poses + 3DGS”—FSGR uses **WRIVA poses** and VGGT **features only**.
- That our taxonomy is **complete** for all scenes.

---

## Reviewer-facing one-liner

> Contribution = **fixed evaluation + comparative failure taxonomy + 7-row supporting table** on real WRIVA data; not a new model or leaderboard win.

---

## Response to factorial design feedback

> Early drafts confounded **pose source** and **renderer** (WRIVA+NeRF vs VGGT-bundle+COLMAP+3DGS). We restructured Table 1 as pose × renderer + FSGR, all on the **same 10 test images**, with COLMAP **train-only** SfM so test geometry does not initialize Gaussians.
