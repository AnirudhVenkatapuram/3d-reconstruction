# Home disk full — audit and scratch migration

Your home quota is **200 GB / ~100% used**; scratch has **~9.7 TB free**.

## Largest items (measured on Rivanna)

| Path | ~Size | Safe to move? | Scratch target |
|------|-------|---------------|----------------|
| `~/.cache/pip` | **24 GB** | Yes (purge or move) | `/scratch/$USER/cache/pip` |
| `~/.cache/huggingface` | **14 GB** | Yes | `/scratch/$USER/cache/huggingface` |
| `~/.cache/torch` | **5.5 GB** | Yes | `/scratch/$USER/cache/torch` |
| `~/.conda/pkgs` | **37 GB** | Yes | `/scratch/$USER/conda/pkgs` |
| `~/.conda/envs/*` | **~74 GB** | Recreate active envs on scratch | `/scratch/$USER/conda/envs` |
| `~/anaconda3` | **very large** (du times out) | Remove if unused | — (use weka miniforge) |
| `~/.local/lib` | **9.9 GB** | Partial (pip --user) | optional |
| `~/Physics_Testing` | **20 GB** | Yes (research data) | `/scratch/$USER/Physics_Testing` |
| `~/nerf/data` | **1.2 GB** | Yes | `/scratch/$USER/nerf/data` |
| `~/nerf/outputs` | **1.0 GB** | Yes | `/scratch/$USER/nerf/outputs` |

### Active conda envs in home (NeRF-related)

| Env | Size |
|-----|------|
| `nerfstudio` | 12 GB |
| `ns2` | 7.8 GB |
| `vggt` | 7.0 GB |
| `mast3r` | 5.2 GB |
| `ssas` / `ssas-pre` | ~5 GB each (partial installs from quota error) |

**Why SSAS setup failed:** `pip install torch` writes to `~/.cache/pip` and installs into `~/.conda/envs/ssas*` — both on full home.

## Quick reclaim (no script)

```bash
pip cache purge                    # ~24 GB
conda clean -a -y                  # after moving pkgs dir
rm -rf ~/.conda/envs/ssas ~/.conda/envs/ssas-pre  # if broken partial installs
```

## Automated migration

```bash
# Preview
bash /home/qzf7nj/nerf/ssas/env/migrate_home_to_scratch.sh --dry-run

# Execute (moves caches + nerf data/outputs/renders, symlinks back)
bash /home/qzf7nj/nerf/ssas/env/migrate_home_to_scratch.sh --execute
```

Then add to `~/.bashrc` after conda init:

```bash
source /home/qzf7nj/nerf/ssas/env/scratch_paths.sh
```

Recreate SSAS envs on scratch:

```bash
source ~/nerf/ssas/env/scratch_paths.sh
bash ~/nerf/ssas/env/setup_ssas_envs.sh all
```

## Moving the whole nerf repo (optional, ~2.5 GB)

```bash
rsync -a ~/nerf/ /scratch/$USER/nerf/
# Work from scratch clone; set NERF_ROOT=/scratch/$USER/nerf in Slurm
```

Slurm scripts already honor `NERF_ROOT` when set via `scratch_paths.sh`.

## Moving conda envs (ns2, vggt, …)

New envs go to scratch automatically after `scratch_paths.sh` + `.condarc` update.

To migrate an existing env:

```bash
conda create -p /scratch/$USER/conda/envs/ns2 --clone ns2
conda activate /scratch/$USER/conda/envs/ns2
conda env remove -n ns2 -y   # only after verifying clone works
```

## anaconda3

Your shell uses **miniforge on weka** (`~/.bashrc`), not `~/anaconda3`. If you no longer use anaconda3:

```bash
# Verify: which conda  → should NOT be ~/anaconda3
du -sh ~/anaconda3   # confirm size when idle
# rm -rf ~/anaconda3   # largest single reclaim if confirmed unused
```
