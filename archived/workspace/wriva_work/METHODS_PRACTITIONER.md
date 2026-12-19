# Methods (practitioner summary)

**Full detail:** checkpoint paths, steps, and eval splits — [PAPER_PROTOCOL.md](PAPER_PROTOCOL.md).

---

## Data

- **WRIVA Public Data** (IEEE DataPort, DOI [10.21227/cjk5-gf33](https://doi.org/10.21227/cjk5-gf33)).
- **Scene:** Processed Nerfstudio-style packs under scratch `wriva_work_exports/` (e.g. `t02_v01_s00_input` = 100% capture, `t02_v01_s00_input_75pct` = 75% subset).
- **Primary paper table:** pose source (WRIVA / COLMAP / VGGT) × renderer (Nerfacto / Splatfacto) + FSGR on locked packs — see [`PAPER_TABLE_7ROW.md`](PAPER_TABLE_7ROW.md).
- **Legacy 3DGS path:** older `vggt_bundles/` with full-bundle COLMAP; not used for Table 1.

---

## Pipeline A — NeRF (nerfacto, Nerfstudio)

1. **Input:** Images + poses from the **processed pack**. **Protocol v2:** [`scripts/generate_locked_splits.py`](scripts/generate_locked_splits.py) emits **`transforms_train.json` / `transforms_val.json` / `transforms_test.json`** and a merged **`transforms.json`** that includes **`train_filenames` / `val_filenames` / `test_filenames`** so Nerfstudio’s dataparser uses **fixed** train/val/test indices (not `train_split_fraction` on the merged sort order). Older packs: [`scripts/patch_locked_pack_split_filenames.py`](scripts/patch_locked_pack_split_filenames.py).
2. **Training:** **Nerfacto**; v2 primary outputs live under **`outputs_ds4_locked_v2_explicit_split_i30k/`** (30k steps, ds4). Legacy fair 75% baseline: `outputs_ds4_i30k` — see [PAPER_PROTOCOL.md](PAPER_PROTOCOL.md).
3. **Evaluation:** `run_nerf_metrics.py --load-config <config.yml> --split test` — same **PSNR / SSIM / LPIPS** as training eval; optional `--render-dir` for GT–pred PNGs. With filename lists present, **test** = frames in **`test_filenames`** (same set as `transforms_test.json`).

**Practitioner note:** Changing **train downscale** changes **effective** GT resolution for NeRF—do not compare ds8 and ds4 numbers as a single “gain” without explanation ([PAPER_PROTOCOL.md](PAPER_PROTOCOL.md)).

---

## Pipeline A′ — Splatfacto on WRIVA poses (protocol v2 primary)

1. **Input:** Same locked **`nerfstudio-data`** pack as NeRF (shared poses).
2. **Training:** **Splatfacto**; v2 primary outputs under **`gs_locked_v2_explicit_split/`** (30k steps, ds4). Point init: Nerfstudio default / random cloud (no COLMAP sparse in this milestone).
3. **Evaluation:** Same `run_nerf_metrics.py` on the splatfacto **config.yml** and **test** split.

## Pipeline B — COLMAP poses (paper rows 3–4)

1. **Input:** Train-only COLMAP SfM + registered val/test ([`run_colmap_train_only_register.py`](scripts/run_colmap_train_only_register.py)).
2. **Export:** [`colmap_sparse_to_transforms.py`](scripts/colmap_sparse_to_transforms.py) → `nerfstudio-data` with preserved filename lists.
3. **Training / eval:** Nerfacto and Splatfacto on exported poses; same `run_nerf_metrics.py`.

## Pipeline C — VGGT poses (paper rows 5–6)

1. **Input:** VGGT feedforward reconstruction; sparse binaries are a **format bridge** for Nerfstudio, not classical COLMAP SfM “on top of” VGGT.
2. **Export:** [`vggt_sparse_to_transforms.py`](scripts/vggt_sparse_to_transforms.py).
3. **Training / eval:** Nerfacto and Splatfacto on VGGT poses.

**Practitioner note:** Failures may come from **pose source**, **initialization**, or **optimization**—qualitative tags help localize whether the problem looks **geometric** (floaters) vs **appearance** (blur).

---

## Comparing 100% vs 75%

- **Protocol v2 locked packs:** Same **10** test stems for **nerfacto** and **splatfacto**; **paired** 100% vs 75% deltas across all test views ([`METRICS_LOCKED_V2.md`](METRICS_LOCKED_V2.md)).
- **Legacy v1 VGGT bundles:** Different test sets → report **aggregates** and use **`paired_stems_metrics.py`** only on **stem intersection** for per-view deltas.

---

## Ethics / data use

- Cite WRIVA and respect **DataPort** terms; **public** data.
