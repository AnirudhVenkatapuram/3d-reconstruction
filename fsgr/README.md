# FSGR — Feature-Steered Gaussian Refinement

Implements feature-steered 3D Gaussian splatting on top of Nerfstudio's `splatfacto`, guided by precomputed VGGT saliency / attention tokens.

## Layout

```
fsgr/
├── pyproject.toml
├── configs/default.yaml
├── fsgr/                    # Python package
│   ├── vggt_backbone.py
│   ├── feature_cache.py
│   ├── losses.py
│   ├── model.py
│   └── standalone/          # gsplat-only ablation rig
├── scripts/                 # SLURM pipeline
└── tests/
```

## Install

```bash
conda activate ns2
pip install -e ./fsgr
ns-train fsgr --help
```

## Run on locked evaluation packs

```bash
export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
bash fsgr/scripts/submit_fsgr_pipeline.sh
```

Pipeline chains three Slurm jobs:

1. **Precompute** — VGGT features → `<PACK>/fsgr_cache/`
2. **Train** — `ns-train fsgr` → `<PACK>/fsgr_locked_v2/`
3. **Metrics** — same eval protocol as rows 1–2

## Artifact paths (on scratch)

| Artifact | Path |
|----------|------|
| VGGT feature cache | `<PACK>/fsgr_cache/` |
| Trained model | `<PACK>/fsgr_locked_v2/` |

**Note:** FSGR uses **WRIVA export poses** (same as baseline splat). VGGT supplies feature guidance only, not camera poses.

## Tests

```bash
cd fsgr && pytest -q
```

CPU-only; mocks VGGT with deterministic synthetic features.
