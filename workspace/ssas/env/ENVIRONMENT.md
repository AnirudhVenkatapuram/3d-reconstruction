# SSAS Rivanna environments

| Env | Purpose |
|-----|---------|
| `ns2` | Existing baselines (nerfacto, splatfacto, FSGR) — unchanged |
| `ssas-pre` | DINOv3 precompute, pair graph, splits, geometry fuse CLIs |
| `mast3r` | MASt3R pairwise inference only |
| `ssas` | `ns-train ssas` training + eval |

## Create

```bash
# One-time: move caches off home (see HOME_DISK_MIGRATION.md)
bash /home/qzf7nj/nerf/ssas/env/migrate_home_to_scratch.sh --execute
echo 'source ~/nerf/ssas/env/scratch_paths.sh' >> ~/.bashrc

source ~/nerf/ssas/env/scratch_paths.sh
bash ~/nerf/ssas/env/setup_ssas_envs.sh all
```

Envs install under `/scratch/$USER/conda/envs/` when `scratch_paths.sh` is sourced.

If `fpsample` / nerfstudio pip fails with `No such file ... ~/.local/bin/ninja`, install build tools in the active env:

```bash
conda activate /scratch/$USER/conda/envs/ssas
unset CMAKE_MAKE_PROGRAM
conda install -y -c conda-forge ninja cmake cxx-compiler
pip install "nerfstudio>=1.1.0" "gsplat>=1.0.0" torchmetrics
```

## Slurm modules (GPU jobs)

```bash
module load gcc/11.4.0
module load cuda/12.4.1
export PYTHONNOUSERSITE=1
```

## Model weights (scratch)

- `/scratch/$USER/models/dinov3/`
- `/scratch/$USER/models/mast3r/`
- `/scratch/$USER/models/dreamsim/` (eval optional)

## MASt3R source

Default clone path: `/scratch/$USER/src/mast3r` (override `MAST3R_SRC`).

## Verify

```bash
conda activate ssas-pre && ssas-build-splits --help
conda activate ssas && ns-train ssas --help
```
