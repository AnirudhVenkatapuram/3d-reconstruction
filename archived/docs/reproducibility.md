# Reproducibility checklist

- **Env:** `ns2` from `environment/nerfstudio_environment.yml`; `pip install -e ./fsgr`
- **Metric:** DreamSim `open_clip_vitb32`, `dreamsim==0.2.1`
- **Train:** 30k iterations, downscale 4 for NeRF/splat fair comparison
- **Splits:** nested `sorted` packs with asserted identical val/test; optional `TRAIN_INCL=1`
- **COLMAP:** train-only SfM per budget; report registration coverage on altitude scenes
- **GPU:** match `gsplat` CUDA arch (Rivanna: `--constraint=a6000`)
- **Aggregate:** `aggregate_nested_budget_tables.py` / `aggregate_fsgr_paper2.py` into `results/`

Full steps: [reproduction.md](reproduction.md) · Protocol: [evaluation-protocol.md](evaluation-protocol.md).
