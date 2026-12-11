# Frozen camera-clearance diagnostic

Training-derived camera exclusion volumes are heuristic. All variants mask opacity without SGD; the original parameters are restored. This screen is not a compression or geometry-accuracy result.

| Field | Variant | DreamSim | PSNR | SSIM | LPIPS | Suppressed | Per-view gate |
|---|---|---:|---:|---:|---:|---:|---|
| t04_seed42_stock_depth_output | frozen | 0.42439071 | 13.8133 | 0.443593 | 0.652091 | 0 | reference |
| t04_seed42_stock_depth_output | empty25 | 0.41442945 | 13.7987 | 0.438177 | 0.644862 | 22021 | fail |
| t04_seed42_depth_001 | frozen | 0.39058144 | 13.8368 | 0.437475 | 0.640287 | 0 | reference |
| t04_seed42_depth_001 | empty25 | 0.38893479 | 13.9328 | 0.432142 | 0.631532 | 22797 | fail |
| t02_seed43_stock_depth_output | frozen | 0.26772183 | 15.3556 | 0.367387 | 0.533062 | 0 | reference |
| t02_seed43_stock_depth_output | empty25 | 0.27559066 | 15.4199 | 0.366985 | 0.529910 | 302335 | fail |
| t02_seed43_depth_001 | frozen | 0.28189083 | 14.9513 | 0.362196 | 0.541904 | 0 | reference |
| t02_seed43_depth_001 | empty25 | 0.28399724 | 15.0126 | 0.360915 | 0.542087 | 307900 | fail |

Settings passing the original per-view gate for every recorded field: none. Thresholds were not selected separately for each validation image. These are validation diagnostics; a gate pass does not establish broad generalization.
