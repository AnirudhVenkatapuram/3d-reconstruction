# Pose errors — nested 100% pack

Reference: WRIVA `/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100/transforms.json`.
Estimates: `pose_exports/{colmap,vggt}_nested_100pct/transforms.json`.

Errors after **Sim(3) Umeyama** alignment of camera centers (scale + rigid) onto the WRIVA frame. Translation in meters; rotation as geodesic angle in degrees. Frames = intersection of stems.

| Pose source | n paired | Sim(3) scale | med t (m) | mean t (m) | med R (°) | mean R (°) | ref-only | est-only |
|-------------|---------:|-------------:|----------:|-----------:|----------:|-----------:|---------:|---------:|
| COLMAP | 99 | 2.7951 | 0.417 | 0.803 | 0.580 | 0.733 | 1 | 0 |
| VGGT | 100 | 14.2960 | 0.133 | 0.159 | 0.541 | 0.651 | 0 | 0 |

COLMAP may drop unregistered views (`n_est` < `n_ref`). Do not interpret raw unaligned center distances — scales differ.
