# SSAS environments

| Env | Purpose |
|-----|---------|
| `ns2` | Existing baselines (nerfacto, splatfacto, FSGR) — unchanged |
| `ssas-pre` | DINOv3 precompute, pair graph, splits, geometry fuse CLIs |
| `mast3r` | MASt3R pairwise inference only |
| `ssas` | `ns-train ssas` training + eval |

## Create

```bash
# Optional overrides (defaults are under $HOME):
#   export SSAS_MODEL_ROOT=...   # DINOv3 / MASt3R / DreamSim weights
#   export MAST3R_SRC=...        # MASt3R clone
#   export CONDA_ENVS_PATH=...   # if you install envs outside conda's default

bash ssas/env/setup_ssas_envs.sh all
```

If `fpsample` / nerfstudio pip fails with `No such file ... ~/.local/bin/ninja`, install build tools in the active env:

```bash
conda activate ssas
unset CMAKE_MAKE_PROGRAM
conda install -y -c conda-forge ninja cmake cxx-compiler
pip install "nerfstudio>=1.1.0" "gsplat>=1.0.0" torchmetrics
```

## GPU jobs

Load a CUDA-capable toolchain as appropriate for your cluster, then:

```bash
export PYTHONNOUSERSITE=1
```

## Model weights

Defaults (override with `SSAS_MODEL_ROOT`):

- `$SSAS_MODEL_ROOT/dinov3/`
- `$SSAS_MODEL_ROOT/mast3r/`
- `$SSAS_MODEL_ROOT/dreamsim/` (eval optional)

## MASt3R source

Default clone path: `$MAST3R_SRC` (default `$HOME/src/mast3r`).

## Verify

```bash
conda activate ssas-pre && ssas-build-splits --help
conda activate ssas && ns-train ssas --help
```
