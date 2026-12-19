# Paper / project progress (WRIVA · JHU APL building)

## Dataset (correct source)

- **Name:** [WRIVA Public Data](https://ieee-dataport.org/open-access/wriva-public-data) (IEEE DataPort, open access).
- **DOI:** [10.21227/cjk5-gf33](https://doi.org/10.21227/cjk5-gf33)  
- **Content:** Real-world imagery (e.g. `*.jpg`, `*.json`, `*.tif` per DataPort listing). This project uses the **Johns Hopkins University Applied Physics Laboratory** building scene (outdoor / facade), **not** Blender synthetic sets such as Lego.
- **On Rivanna (scratch):**
  - **Tier-1 / challenge downloads (raw zips and categories):**  
    `/scratch/qzf7nj/wriva/tier1/`  
    (e.g. `camera-models`, `image-resolution`, `reconstructed-area`, and related `wriva-challenge-datasets-*.zip`).
  - **Nerfstudio / experiment packs (processed exports for this paper):**  
    `/scratch/qzf7nj/wriva/wriva_work_exports/`  
    e.g. `t02_v01_s00_input` (100%), `t02_v01_s00_input_75pct`, etc.
  - **VGGT + COLMAP + 3DGS bundles:**  
    `/scratch/qzf7nj/wriva/vggt_bundles/` (e.g. `100pct`, `75pct`).

*(Older notes in this repo that mention the **Lego** synthetic dataset refer to a **prior** onboarding exercise, not the current WRIVA paper work.)*

---

## Current work (July 2026) — 7-row factorial matrix

**Goal:** Pose source × view synthesis on one WRIVA outdoor scene with **fixed** train/val/test splits (`t02_v01_s00_input_locked_v2_100`). Same 10 test stems (`image_000091`–`image_000100`) where poses exist. Failure taxonomy is primary; metrics table is supporting.

**Orchestration:** `wriva_work/scripts/submit_paper_matrix_pipeline.sh` · job log: `wriva_work/PAPER_MATRIX_JOBS.md`

| Row | Method | Status |
|-----|--------|--------|
| 1 | WRIVA + NeRF | **Done** (Slurm 11586729) |
| 2 | WRIVA + 3DGS | **Done** (11586729) |
| 3 | COLMAP + NeRF | **Done** (16838438 `[0]` → metrics 16838439) |
| 4 | COLMAP + 3DGS | **Done** (16838438 `[1]` → metrics 16838439) |
| 5 | VGGT + NeRF | **Done** (17020373 → metrics 17020375) |
| 6 | VGGT + 3DGS | **Done** (17020374 → metrics 17020375) |
| 7 | FSGR 100% | **Done** (12807846) |
| 7b | FSGR 75% | **Blocked** — broken VGGT import on scratch |

### COLMAP pipeline (rows 3–4) — latest

| Step | Status | Notes |
|------|--------|-------|
| Train-only SfM | **Done** | 81/85 train images registered; sparse at `.../colmap_sfm_locked/sparse/0/` |
| Holdout registration | **Done** | 14/15 val+test registered; `image_000092.jpg` failed |
| Pose export | **Done** | `pose_exports/colmap_100pct/transforms.json` — 95 frames |
| Train nerfacto + splatfacto | **Done** | Job **16838438** — 1h20m (NeRF) + 29m (3DGS) |
| Metrics | **Done** | Job **16838439** — 13m |

**COLMAP test metrics (9/10 views; `image_000092` missing pose):**

| Row | PSNR | SSIM | LPIPS |
|-----|------|------|-------|
| 3 COLMAP + NeRF | 11.45 ± 1.94 | 0.271 | 0.866 |
| 4 COLMAP + 3DGS | 11.04 ± 1.19 | 0.213 | 0.791 |

**Table 1:** `wriva_work/PAPER_TABLE_7ROW.md` — **all 7 rows complete**.

### VGGT pipeline (rows 5–6) — complete (2026-07-15)

| Step | Job | Runtime | Notes |
|------|-----|---------|-------|
| Inference + export | 17020372 | 2m20s | 100/100 frames; ml_at_uva + A6000 |
| NeRF train | 17020373 | 1h28m | |
| 3DGS train | 17020374 | 28m | |
| Metrics | 17020375 | 3m41s | **10/10 test views** |

| Row | PSNR | SSIM | LPIPS |
|-----|------|------|-------|
| 5 VGGT + NeRF | 15.57 ± 1.57 | 0.333 | 0.692 |
| 6 VGGT + 3DGS | 14.21 ± 2.25 | 0.294 | 0.614 |

**COLMAP coverage caveat:** Training uses **81 train / 5 val / 9 test** views (not full locked 85/5/10) because 4 train + 1 test image lack COLMAP poses. Dropped filenames recorded in `colmap_dropped_filenames` inside `transforms.json`.

**Fixes applied (2026-07-08):**
- `run_colmap_train_only_register.py` — pycolmap 3.10 `IncrementalMapper` API for holdout registration
- `colmap_sparse_to_transforms.py` — filter split lists to registered frames only; `cam_from_world` 3.10 fix
- `sbatch_colmap_locked_v2_train.slurm` — incremental `images_4` downscale; drop unsupported CLI flags

**Measured PSNR (locked v2 100%, test split):** WRIVA+NeRF 15.63 · WRIVA+3DGS 14.12 · COLMAP+NeRF 11.45 · COLMAP+3DGS 11.04 · **VGGT+NeRF 15.57** · **VGGT+3DGS 14.21** · FSGR 12.66

**Table 1:** `wriva_work/PAPER_TABLE_7ROW.md` — **all 7 rows complete** (VGGT used full 10/10 test views).

**Still needed for FSGR 75%:** restore/run FSGR pipeline after VGGT rows complete.

**VGGT rows 5–6 submitted (2026-07-15):** inference **17020260** → train **17020261** + **17020262** → metrics **17020263**. Full VGGT repo at `/scratch/qzf7nj/vggt`; Slurm sets `PYTHONPATH` automatically (no login-node export needed).

---

## Side experiment — A2 varying-altitudes (300 frames, not paper Table 1)

**Goal:** See how WRIVA+NeRF / WRIVA+3DGS perform on a larger same-site pack without changing the locked paper dataset.

| Item | Path / value |
|------|----------------|
| Raw WRIVA scene | `/scratch/qzf7nj/wriva/tier1/varying-altitudes/t04_v01_s00_r06_VaryingAltitudes_A01` |
| Exported pack | `.../wriva_work_exports/t04_v01_s00_input` (300 frames) |
| Experimental locked pack | `.../t04_v01_s00_input_exp_300` — **255 train / 15 val / 30 test** (same 0.1/0.05 sorted fractions) |
| Train outputs | `outputs_ds4_exp_a2_i30k`, `gs_exp_a2` |
| Metrics | `metrics_eval_exp_a2/` |

Submit chain: `bash wriva_work/scripts/submit_a2_dreamsim_chain.sh` · job log: `wriva_work/A2_DREAMSIM_JOBS.md`

**Caveats:** mixed resolutions/aspects, 18 security cameras, dynamics; test stems are `image_000271`–`image_000300` (not the paper’s 10 stems).

### A2 experimental results (job 17039501)

Aggregate test metrics from `metrics_eval_exp_a2/` (30 images; no DreamSim in these JSONs):

| Method | PSNR | SSIM | LPIPS |
|--------|------|------|-------|
| nerfacto | 12.3363 | 0.3096 | 0.8719 |
| splatfacto | 12.6046 | 0.3822 | 0.7561 |

Chain jobs: A2 train/metrics **17039453 / 17039500 / 17039501** (completed). WRIVA retrain **17039502** still has array task 2 **PENDING (Priority)**; rerender **17039503** and DreamSim **17039504** wait on dependency. See `wriva_work/A2_DREAMSIM_JOBS.md`.

### DreamSim on 7-row matrix (2026-07-16)

- Dedicated env: `/scratch/qzf7nj/conda/envs/dreamsim` (venv + `dreamsim` pip); weights in `/scratch/qzf7nj/models/dreamsim/`
- Scorer: `wriva_work/scripts/run_dreamsim_metrics.py` (composite or `gt_*/pred_*` pairs)
- Pass 1 complete (job **17035084**); rows 1–2 need full 10-view rerender after WRIVA checkpoint restore
- Updated table: `wriva_work/PAPER_TABLE_7ROW.md`

---

## Paper direction (current)

- **Primary goal (v1):** A **practitioner-facing operating regime** — help someone deploying **standard** NeRF vs. **VGGT + COLMAP + 3DGS (splatfacto)** on **real** captures understand **what tends to go wrong**, **what it looks like**, and **how to read metrics honestly** (not “which method wins on a leaderboard”).
- **Thesis:** *Where* and *when* each stack breaks on the WRIVA APL scene; **comparative failure taxonomy** (same tags across pipelines); **aligned eval protocol** + aggregate / paired-stem caveats (`PAPER_SCOPE.md`).
- **What “success” looks like:** Readers leave with (1) **recognizable symptoms** tied to **tags**, (2) **intuition** about **capture** (e.g. 100% vs 75%) and **test overlap**, (3) **reproducible** commands/paths, not a new SOTA method.
- **v1 scope:** Finish with **existing** runs, **`failure_taxonomy_template.tsv`**, **figures** from `paper_worst_stills_*`, and **writing** structured around the practitioner angle. **Not** in v1: **few-shot / sparse-view 3DGS** method comparisons — see **Deferred** below.
- **Tracking:** `wriva_work/paper_progress.json`. **Frozen checkpoints:** `wriva_work/PAPER_PROTOCOL.md`.
- **Scope & metrics wording:** `wriva_work/PAPER_SCOPE.md`
- **Related work outline:** `wriva_work/RELATED_WORK.md`

### Deferred (after v1 paper)

- **Few-shot / sparse-view 3DGS** (priors, ensembling, diffusion-assisted sparse pipelines): follow-on; not required for this manuscript. **Priority:** ship practitioner-regime paper first.

---

## Done (high level)

| Area | Status |
|------|--------|
| Nerfstudio env + Rivanna jobs | In use (`ns2`, Slurm scripts under `wriva_work/scripts/`) |
| NeRF (Nerfacto) on WRIVA packs | Trained (ds8 / ds4 qlt on 75%; 100% test metrics) |
| NeRF **ds4 i30k** fair baseline (75%) | **Complete** — `step-000029999.ckpt` under `outputs_ds4_i30k/.../2026-04-11_093405/` |
| VGGT bundles + COLMAP + splatfacto | Pipelines run (`gs_outputs_colmap_v2`, v3, quality, MP4s) |
| Per-view metrics script | `run_nerf_metrics.py` + Slurm wrappers |
| NeRF 75% **ds8 vs ds4_qlt** metrics | Done (job `11505744`; cross-res caveat for numbers) |
| **3DGS 100% vs 75%** metrics (same `gs_outputs_colmap_v2`) | **Done** (job `11505769`) — see **numbers below** |
| Fair NeRF compare scaffolding | `sbatch_nerf_train_75pct_ds4_matched.slurm` + `sbatch_nerf_metrics_compare_75pct_fair.slurm` |
| Live `ns-viewer` from laptop | Documented; HPC limits → **renders / MP4** for figures |
| GT\|pred stills for figures (NeRF i30k + splat 100% / 75%) | **Done** — `paper_worst_stills_11511706/` (see Key files / scripts) |
| Taxonomy TSV (eval views, tags + severity) | **Done** for NeRF ds4 i30k + splatfacto 100% + 75% (`failure_taxonomy_template.tsv`) |
| Paper scope + paired-stem wording | **Done** — `PAPER_SCOPE.md`, `paired_stems_metrics.py`, `paired_splatfacto_100_vs_75_stems.csv` |
| **7-row factorial matrix (locked v2)** | **7/7 rows measured** — full Table 1 complete |

### 3DGS aggregate metrics (splatfacto, `gs_outputs_colmap_v2`, test split, job 11505769)

| Bundle | Test views | PSNR (mean ± std) | SSIM | LPIPS |
|--------|------------|-------------------|------|-------|
| **100%** | 13 | **14.24 ± 2.87** | 0.392 ± 0.128 | 0.528 ± 0.198 |
| **75%** | 9 | **13.44 ± 2.05** | 0.297 ± 0.118 | 0.643 ± 0.138 |

Per-view **overlap** between test sets is small (only **one** common stem in the delta CSV), so use **aggregate** rows for 100 vs 75 and per-view only where stems match. **Paired deltas on matching stems:** run `wriva_work/scripts/paired_stems_metrics.py` (see `wriva_work/PAPER_SCOPE.md`); optional CSV: `wriva_work/paired_splatfacto_100_vs_75_stems.csv`.

---

## In progress (manuscript) — practitioner-facing regime

- **7-row factorial experiments** — rows 1–4 + 7 measured; VGGT rows 5–6 + FSGR 75% waiting on scratch VGGT repo restore.
- **Core narrative:** draft so **Results / Discussion** foreground **“when things break”** and **what practitioners should look for**; use metrics as **support**, not the hook.
- **Writing:** Related Work positions you vs. **method** papers and **surveys** (see `RELATED_WORK.md`); Intro states **audience** (deployers, integrators) and **non-goals** (no new NVS algorithm).

**Completed (reference):**  
- **Overlap (worst-5 stems):** `wriva_work/worst_k_overlap.md` · `wriva_work/scripts/worst_k_overlap.py`  
- **Fair NeRF metrics (ds4 i30k vs ds4 qlt) — job `11507981`:** JSON/CSV + delta under `.../t02_v01_s00_input_75pct/metrics_eval/` (`*11507981*`). Log: `wriva_work/scripts/nerf_metrics_compare_75pct_fair_11507981.out`. Duplicate job **`11511702`** cancelled.

### Suggested failure tags (pick 1–2 per figure)

`floaters` · `opacity_artifacts` · `blur` · `specular_glass` · `dynamic_ghost` · `foreground_hard` · `sky_ground` · `edge_depth`

---

## Tasks — practitioner-facing operating regime

**Status:** Initial **draft artifacts** are in `wriva_work/` (polish in your LaTeX/Markdown draft).

| # | Task | Artifact |
|---|------|----------|
| 1 | Elevator pitch | [ELEVATOR_AND_CLAIMS.md](wriva_work/ELEVATOR_AND_CLAIMS.md) (opening paragraph) |
| 2 | Claims ledger | [ELEVATOR_AND_CLAIMS.md](wriva_work/ELEVATOR_AND_CLAIMS.md) (*we claim* / *we do not claim*) |
| 3 | Related Work + citations | [RELATED_WORK.md](wriva_work/RELATED_WORK.md) |
| 4–5 | Takeaway box + 100% vs 75% wording | [PRACTITIONER_TAKEAWAYS.md](wriva_work/PRACTITIONER_TAKEAWAYS.md) |
| 6–7 | Figure plan + draft captions | [FIGURE_PLAN.md](wriva_work/FIGURE_PLAN.md) |
| 8 | Methods (plain language) | [METHODS_PRACTITIONER.md](wriva_work/METHODS_PRACTITIONER.md) |
| 9 | Reproducibility appendix | [REPRODUCIBILITY_APPENDIX.md](wriva_work/REPRODUCIBILITY_APPENDIX.md) |
| 10–11 | Limitations + venue | [LIMITATIONS_AND_VENUE.md](wriva_work/LIMITATIONS_AND_VENUE.md) |

**Paper outline (section order):** [PAPER_OUTLINE.md](wriva_work/PAPER_OUTLINE.md)

---

## Next actions (order) — suggested sequence

1. **Restore VGGT repo on scratch** — unblock rows 5–6 and FSGR 75%.
2. **Finish writing** — Table 1 is 5/7 rows; taxonomy figures from measured rows.
3. **Elevator pitch + claims ledger** (tasks 1–2) — locks tone before heavy drafting.
4. **Outline** — intro → methods → results (**regime + taxonomy first**) → discussion / practitioner takeaways → limitations → conclusion.
5. **Figure plan + exports** (tasks 6–7) — visuals drive the regime story.
6. **Draft body** — Related Work (task 3); results + takeaway box (tasks 4–5); methods + appendix (tasks 8–9).
7. **Limitations + venue** (tasks 10–11).

### Conda on Rivanna (login node)

`conda` is **not broken in your envs** — the **`conda` command** is missing because the cluster **miniforge install path moved**:

- `~/.bashrc` still points at `/sfs/weka/applications/202506_build/.../miniforge/24.3.0-py3.11/` — **that path no longer exists**.
- Newer weka builds (`202512_build`) also have broken shebangs referencing the old path.
- Your **actual envs are fine** at `~/.conda/envs/ns2`, `vggt`, etc. Slurm jobs activate via direct bin path (`wriva_work/scripts/slurm_common.sh`).

**Workaround (interactive shell):**
```bash
export PATH="$HOME/.conda/envs/ns2/bin:$PATH"   # ns2 / nerfstudio
# or
export PATH="$HOME/.conda/envs/vggt/bin:$PATH"  # vggt
```

**Optional fix:** update `~/.bashrc` conda-init block to a working miniforge path, or add the `export PATH=...` lines above. Do **not** rely on `conda activate` until the base install is repaired.

**Not next (deferred):** few-shot / sparse 3DGS experiments — see **Deferred** above.

---

## To do (publish path)

- ~~Stills + taxonomy tagging~~ — **done** (TSV + `paper_worst_stills_11511706/`).
- ~~Overlap analysis~~ — **done** (`wriva_work/worst_k_overlap.md`).
- ~~**Practitioner framing drafts**~~ — **drafted** (`ELEVATOR_AND_CLAIMS.md`, `PRACTITIONER_TAKEAWAYS.md`, `FIGURE_PLAN.md`, `METHODS_PRACTITIONER.md`, `REPRODUCIBILITY_APPENDIX.md`, `LIMITATIONS_AND_VENUE.md`, `PAPER_OUTLINE.md`, updated `RELATED_WORK.md`).
- **Merge into manuscript** — paste/edit into your paper template; tune voice and length.
- **Protocol table** — maintain `wriva_work/PAPER_PROTOCOL.md` when checkpoints change.
- **Full draft** — intro through conclusion with **regime-first** results (outline in `PAPER_OUTLINE.md`).

---

## Key files

| File | Purpose |
|------|---------|
| `wriva_work/PAPER_PROTOCOL.md` | Checkpoint / eval table + paths to metrics JSON |
| `wriva_work/PAPER_MATRIX_JOBS.md` | Active Slurm job IDs + failure notes for 7-row matrix |
| `wriva_work/PAPER_TABLE_7ROW.md` | Generated Table 1 (pose × renderer factorial) |
| `wriva_work/scripts/submit_paper_matrix_pipeline.sh` | Submit FSGR + COLMAP + VGGT pipelines |
| `wriva_work/scripts/colmap_sparse_to_transforms.py` | COLMAP sparse → Nerfstudio transforms (filtered splits) |
| `wriva_work/PAPER_SCOPE.md` | v1 scope: capture budgets, hypotheses, 100 vs 75 wording |
| `wriva_work/RELATED_WORK.md` | Related Work (with citations; shorten for venue) |
| `wriva_work/ELEVATOR_AND_CLAIMS.md` | Elevator pitch + claims ledger |
| `wriva_work/PRACTITIONER_TAKEAWAYS.md` | Takeaway box + 100% vs 75% practitioner wording |
| `wriva_work/FIGURE_PLAN.md` | Six-panel figure plan + draft captions |
| `wriva_work/METHODS_PRACTITIONER.md` | Methods summary for practitioners |
| `wriva_work/REPRODUCIBILITY_APPENDIX.md` | Reproducibility appendix draft |
| `wriva_work/LIMITATIONS_AND_VENUE.md` | Limitations + venue notes |
| `wriva_work/PAPER_OUTLINE.md` | Section-by-section outline |
| `wriva_work/scripts/paired_stems_metrics.py` | Pair metrics on `image_stem` intersection (two JSONs) |
| `wriva_work/failure_taxonomy_template.tsv` | Tag worst views for paper figures |
| `wriva_work/paper_progress.json` | Detailed task list (JSON) |
| `wriva_work/scripts/run_nerf_metrics.py` | Per-image PSNR / SSIM / LPIPS |
| `wriva_work/scripts/sbatch_nerf_metrics_compare_75pct_fair.slurm` | Fair NeRF ds4 i30k vs qlt |
| `wriva_work/scripts/sbatch_vggt_3dgs_metrics_compare.slurm` | 100% vs 75% splatfacto metrics |
| `wriva_work/scripts/sbatch_worst_view_stills.slurm` | GT\|pred composites for paper figures (NeRF + splatfacto) |
| `wriva_work/worst_k_overlap.md` | Worst-5 stem overlap (NeRF vs 3DGS JSONs) |
| `wriva_work/paired_splatfacto_100_vs_75_stems.csv` | Paired metrics on **intersection** of test stems (100% vs 75% splatfacto) |
| `.../paper_worst_stills_11511706/` (see scratch) | Rendered stills: `renders_nerf_ds4_i30k/`, `renders_splatfacto_100pct/`, `renders_splatfacto_75pct/` |

---

## Citation snippet (for the paper)

> WRIVA Public Data, IEEE DataPort, DOI: 10.21227/cjk5-gf33.  
> See dataset page for full author list and terms of use.

Adjust to your venue’s style and add any **scene / subset** identifier your experiments fix (e.g. processed pack name under `wriva_work_exports`).
