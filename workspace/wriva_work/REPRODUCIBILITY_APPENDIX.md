# Reproducibility appendix (draft)

**Environment:** Conda env **`ns2`** (Nerfstudio / project standard on Rivanna).  
**User:** replace `/scratch/qzf7nj` with your scratch prefix if different.

**GPU vs login node:** Importing **`nerfstudio`** and running **`ns-train` / `ns-eval`** require a **GPU allocation** on Rivanna (e.g. `sbatch` scripts under `wriva_work/scripts/`, or interactive `srun --gres=gpu:1 --pty bash`). Use the **login node** only for editing and **CPU** steps (e.g. `generate_locked_splits.py`, COLMAP CPU SfM).

---

## Key directories

| Purpose | Path |
|---------|------|
| WRIVA packs (NeRF) | `/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_75pct` (and `t02_v01_s00_input` for 100%) |
| VGGT + 3DGS bundles | `/scratch/qzf7nj/wriva/vggt_bundles/100pct`, `.../75pct` |
| Metrics JSON (examples) | `.../t02_v01_s00_input_75pct/metrics_eval/`; `.../vggt_bundles/*/metrics_3dgs/` |
| Figure stills (example job) | `/scratch/qzf7nj/wriva/wriva_work_exports/paper_worst_stills_11511706/` |

---

## Scripts (repo)

| Script | Role |
|--------|------|
| `wriva_work/scripts/generate_locked_splits.py` | Build `transforms_train/val/test.json` + merged `transforms.json` + `split_manifest_v2.json` (CPU) |
| `wriva_work/scripts/merge_transforms_json_for_nerfstudio.py` | Repair: write `transforms.json` from split files if an older pack omitted it |
| `wriva_work/scripts/sbatch_locked_splits_prep.slurm` | Slurm: generate `*_locked_100` and `*_locked_75` packs |
| `wriva_work/scripts/sbatch_nerf_train_locked_v2.slurm` | GPU: nerfacto on locked pack (`NERF_PACK`, ds4, `outputs_ds4_locked_v2_i30k`) |
| `wriva_work/scripts/sbatch_splatfacto_locked_v2.slurm` | GPU: splatfacto + `nerfstudio-data` on same locked pack (`gs_locked_v2`) |
| `wriva_work/scripts/sbatch_locked_v2_metrics.slurm` | GPU: `run_nerf_metrics.py` + renders for locked packs; optional `INCLUDE_NERFACTO=1` |
| [`METRICS_LOCKED_V2.md`](METRICS_LOCKED_V2.md) | v2 metrics paths; **primary** = explicit eval (job 11586729) |
| `scripts/patch_locked_pack_split_filenames.py` | Add `train_filenames` / `val_filenames` / `test_filenames` to merged `transforms.json` |
| `scripts/sbatch_locked_v2_retrain_explicit_split_array.slurm` | GPU array: nerfacto + splatfacto retrains with explicit splits |
| `scripts/sbatch_locked_v2_metrics_explicit_split.slurm` | GPU: metrics for explicit-split output dirs |
| `scripts/submit_locked_v2_explicit_split_pipeline.sh` | Patch + submit retrain + dependent metrics |
| `wriva_work/SPLIT_PROTOCOL_V2.md` | Locked splits, COLMAP no-leak rules, pose-parity guidance |
| `wriva_work/scripts/run_nerf_metrics.py` | Per-image PSNR/SSIM/LPIPS + optional `--render-dir` |
| `wriva_work/scripts/sbatch_nerf_metrics.slurm` | NeRF metrics on a pack |
| `wriva_work/scripts/sbatch_vggt_3dgs_metrics_compare.slurm` | 100% vs 75% splatfacto metrics |
| `wriva_work/scripts/sbatch_nerf_metrics_compare_75pct_fair.slurm` | Fair NeRF ds4 i30k vs qlt |
| `wriva_work/scripts/sbatch_worst_view_stills.slurm` | GT–pred stills for NeRF + splatfacto |
| `wriva_work/scripts/paired_stems_metrics.py` | Pair metrics on `image_stem` intersection |
| `wriva_work/scripts/worst_k_overlap.py` | Worst-k stem overlap across JSONs |
| `wriva_work/scripts/plot_locked_v2_figures.py` | 2D/3D chart PNGs → `wriva_work/figures_locked_v2/` (from explicit-split CSVs) |
| `wriva_work/scripts/plot_locked_v2_ideal_figures.py` | Synthetic “ideal” teaching PNGs (`locked_v2_ideal_*.png`) + DreamSim-style distance (illustrative, not from `dreamsim` package) |

**Repo root for paths:** `/home/qzf7nj/nerf` (adjust if cloned elsewhere).

---

## Minimal command examples

**Activate env (Rivanna-style):**

```bash
source "$CONDA_PREFIX/../etc/profile.d/conda.sh"  # or conda init
conda activate ns2
```

**Per-image metrics + composites:**

```bash
cd /scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_75pct
python /home/qzf7nj/nerf/wriva_work/scripts/run_nerf_metrics.py \
  --load-config outputs_ds4_i30k/unnamed/nerfacto/2026-04-11_093405/config.yml \
  --output-json ./metrics_eval/nerf_metrics_rerun.json \
  --split test --top-k 10 \
  --render-dir ./metrics_eval/renders_rerun
```

**Paired stems (100% vs 75% splatfacto JSONs):**

```bash
python /home/qzf7nj/nerf/wriva_work/scripts/paired_stems_metrics.py \
  /scratch/qzf7nj/wriva/vggt_bundles/100pct/metrics_3dgs/splatfacto_100pct_gs_outputs_colmap_v2_11505769.json \
  /scratch/qzf7nj/wriva/vggt_bundles/75pct/metrics_3dgs/splatfacto_75pct_gs_outputs_colmap_v2_11505769.json \
  --label-a 100pct --label-b 75pct --csv-out paired.csv
```

---

## Frozen protocol table

See [PAPER_PROTOCOL.md](PAPER_PROTOCOL.md) for **exact** config paths and checkpoint steps used in the paper.

---

## Job IDs (reference)

| Job | Job |
|-----|-----|
| 3DGS 100 vs 75 metrics | 11505769 |
| Fair NeRF ds4 i30k vs qlt | 11507981 |
| Worst-view stills bundle | 11511706 |
| Locked v2 explicit retrain (array 0–3) | 11586728 |
| Locked v2 explicit metrics | 11586729 |

Logs may live under `wriva_work/scripts/*_<jobid>.out` if submitted from that directory.
