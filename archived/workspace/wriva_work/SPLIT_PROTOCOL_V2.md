# Protocol v2: locked train/val/test + no COLMAP test leakage

This supersedes ad-hoc `train_split_fraction` usage and “SfM on all images then train on a subset” for the WRIVA paper pipeline.

---

## Workflow summary

| Step | Where | Notes |
|------|--------|--------|
| 1 | **CPU / login OK** | [`scripts/generate_locked_splits.py`](scripts/generate_locked_splits.py) → `transforms_train.json`, `transforms_val.json`, `transforms_test.json` + `split_manifest_v2.json` |
| 2 | **GPU node** (`sbatch` / `srun`) | `ns-train nerfacto nerfstudio-data --data <pack>` — Nerfstudio import and training require GPU partition on Rivanna |
| 3 | **CPU or GPU** | COLMAP train-only SfM, then register val/test (see below) |
| 4 | **GPU** | `ns-train splatfacto` on `nerfstudio-data` with **shared WRIVA poses** (preferred) **or** `colmap` dataparser with registered poses |

**Recommendation:** Put long runs in **`sbatch`**; use interactive **`srun --pty`** only for smoke tests (import `nerfstudio`, short `ns-train` dry-run).

**Splat metrics on GPU nodes:** `run_nerf_metrics.py` on **splatfacto** requires a working **gsplat** CUDA build. Load **`module load cuda/12.4.1`** (and gcc) before Python, as in [`sbatch_locked_v2_metrics.slurm`](scripts/sbatch_locked_v2_metrics.slurm); otherwise eval can fail with `AttributeError` in `gsplat`.

---

## Pipeline A — Nerfstudio (`nerfstudio-data`)

1. Start from the **full** processed pack (`transforms.json` + `images/`).
2. Run split generation twice with **identical** `--test-fraction`, `--val-fraction`, `--seed`, and `--split-mode`:

   **100% train (full training pool):**
   ```bash
   python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
     --out "${NERF_PACK}_locked_100" \
     --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted
   ```

   **75% of train only (same val/test):**
   ```bash
   python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
     --out "${NERF_PACK}_locked_75" \
     --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
     --train-subset-fraction 0.75 --copy-images
   ```

3. **`transforms.json` is still required on disk** for some Nerfstudio paths (e.g. downscaled `images_N/`). The generator writes a **merged** `transforms.json` with **`train_filenames` / `val_filenames` / `test_filenames`** so the dataparser does not re-split by fraction. Older packs: run [`scripts/patch_locked_pack_split_filenames.py`](scripts/patch_locked_pack_split_filenames.py) or [`merge_transforms_json_for_nerfstudio.py`](scripts/merge_transforms_json_for_nerfstudio.py) (merge script now adds the same lists).
4. Train with the same **downscale** policy for fair NeRF vs splat comparisons ([`PAPER_PROTOCOL.md`](PAPER_PROTOCOL.md)).

---

## Pipeline B — COLMAP without test leakage

**Do not** run incremental SfM / bundle adjustment on **test** images if the resulting **sparse point cloud** initializes 3D Gaussians. That leaks test geometry into initialization.

**Do:**

1. **SfM only on training images** — build `sparse/0` from a directory containing **only** train filenames (symlinks OK).
2. **Register val and test** with COLMAP **`image_registrator`** (or equivalent) so val/test receive poses **without** triangulating them into the training point cloud used for initialization.
3. **75% budget:** run a **second** train-only COLMAP from **only** the 75% train subset. Do **not** reuse the 100% sparse model to initialize the 75% splat run.

Exact CLI flags depend on your COLMAP build; keep a log of `colmap` version and commands in the appendix.

**Slurm:** There is no one-size-fits-all `sbatch` here yet (paths to COLMAP binaries, image lists, and sparse dirs vary by site). Implement train-only mapping + `image_registrator` locally, then wrap the stable command block in `#SBATCH` as you did for [`sbatch_colmap_3dgs.slurm`](scripts/sbatch_colmap_3dgs.slurm). For **paper v2 primary tables**, prefer splatfacto on **`nerfstudio-data`** + shared WRIVA poses ([`sbatch_splatfacto_locked_v2.slurm`](scripts/sbatch_splatfacto_locked_v2.slurm) / explicit-split retrain array) before investing in COLMAP-no-leak automation.

---

## Cross-pipeline pose parity (gold standard)

Prefer **splatfacto** on **`nerfstudio-data`** using the **same** `transforms_*.json` as **nerfacto**, so both pipelines share WRIVA poses. Point initialization: random / Nerfstudio default **or** sparse points from **train-only** COLMAP (poses aligned to WRIVA for analysis only — document which).

If you publish **COLMAP-pose** splat as a secondary result, report registration or pose error vs WRIVA on val.

---

## Slurm

- [`scripts/sbatch_locked_splits_prep.slurm`](scripts/sbatch_locked_splits_prep.slurm) — CPU job: generate `*_locked_100` and `*_locked_75` from `$NERF_PACK`.

---

## Validation

After generating two packs (100% train vs 75% train):

- `transforms_val.json` and `transforms_test.json` should be **byte-identical** (same val/test stems).
- `train_subset_count` ≈ `ceil(0.75 * train_full_count)` in the 75% manifest.

Use `diff` on `transforms_test.json` between the two output directories.

---

## Capture budgets (canonical naming — Neil nested protocol)

| Budget | How | Role |
|--------|-----|------|
| **100% nested** | `--split-mode sorted` full train pool | Primary full-capture table |
| **90% nested** | `--train-subset-fraction 0.90` on same sorted split | Mid capture-stress (same val/test) |
| **75% nested** | `--train-subset-fraction 0.75` on same sorted split | Lower capture-stress (same val/test) |
| **Topology: interleaved** | `--split-mode interleaved` | Separate ablation — **not** “90% capture” |
| Legacy train-includes-eval | `train ∪ val ∪ test` | Older reconstruction protocol |

Submitters (canonical under `github/jhapl-nerf/wriva_work/scripts/`):
- Nested budgets: `submit_nested_budget_matrix.sh`
- Topology interleaved: `submit_interleaved_matrix.sh`

Aggregate nested: `aggregate_nested_budget_tables.py`.  
Topology-only compare: `aggregate_split_deltas.py` — do **not** treat deltas as capture-budget effects.
