# Data

This repository does **not** ship WRIVA imagery, trained checkpoints, or full metrics JSON files.

## Source dataset

- **Name:** [WRIVA Public Data](https://ieee-dataport.org/open-access/wriva-public-data)
- **DOI:** [10.21227/cjk5-gf33](https://doi.org/10.21227/cjk5-gf33)
- **Scene used in this benchmark:** Johns Hopkins University Applied Physics Laboratory building (outdoor facade), processed pack `t02_v01_s00_input`.

Download the public release and export a Nerfstudio pack with [`scripts/wriva/export_nerfstudio.py`](../scripts/wriva/export_nerfstudio.py).

## Expected layout on HPC scratch

```text
$SCRATCH/wriva/
├── tier1/                          # raw WRIVA downloads
└── wriva_work_exports/
    ├── t02_v01_s00_input/          # 100% processed pack
    ├── t02_v01_s00_input_locked_v2_100/   # locked splits (85/5/10)
    └── t02_v01_s00_input_locked_v2_75/    # 75% train, same val/test
```

Trained models, renders, and per-view metrics JSON live alongside each pack under `outputs_*`, `gs_*`, and `metrics_eval_*` directories. See [docs/reproduction.md](../docs/reproduction.md).
