# Frozen camera-clearance diagnostic

Training-derived camera exclusion volumes are heuristic. All variants mask opacity without SGD; the original parameters are restored. This screen is not a compression or geometry-accuracy result.

| Field | Variant | DreamSim | PSNR | SSIM | LPIPS | Suppressed | Per-view gate |
|---|---|---:|---:|---:|---:|---:|---|
| reconstruction_native_rgb | frozen | 0.17728330 | 22.5420 | 0.692004 | 0.387124 | 0 | reference |
| reconstruction_native_rgb | empty10 | 0.18364292 | 20.4152 | 0.675660 | 0.411297 | 81276 | fail |
| reconstruction_native_rgb | empty25 | 0.15359553 | 20.8216 | 0.663503 | 0.365722 | 168268 | fail |
| reconstruction_native_rgb | guard10 | 0.18364292 | 20.4152 | 0.675660 | 0.411297 | 81275 | fail |
| reconstruction_native_rgb | guard25 | 0.15359571 | 20.8212 | 0.663452 | 0.365797 | 167603 | fail |
| reconstruction_shape_frozen | frozen | 0.04025352 | 24.2927 | 0.747622 | 0.283472 | 0 | reference |
| reconstruction_shape_frozen | empty10 | 0.04031379 | 24.2224 | 0.746691 | 0.284070 | 73625 | fail |
| reconstruction_shape_frozen | empty25 | 0.04371859 | 23.3658 | 0.737540 | 0.292437 | 176611 | fail |
| reconstruction_shape_frozen | guard10 | 0.04031379 | 24.2224 | 0.746691 | 0.284070 | 73624 | fail |
| reconstruction_shape_frozen | guard25 | 0.04372506 | 23.3659 | 0.737545 | 0.292418 | 176027 | fail |
| heldout_native_rgb | frozen | 0.29393570 | 15.2349 | 0.365415 | 0.530013 | 0 | reference |
| heldout_native_rgb | empty10 | 0.29581058 | 15.2610 | 0.364712 | 0.529540 | 129058 | fail |
| heldout_native_rgb | empty25 | 0.29097099 | 15.4050 | 0.362945 | 0.525318 | 309038 | pass |
| heldout_native_rgb | guard10 | 0.29581058 | 15.2610 | 0.364712 | 0.529540 | 129056 | fail |
| heldout_native_rgb | guard25 | 0.29093920 | 15.4049 | 0.362885 | 0.525385 | 308085 | pass |
| heldout_shape_frozen | frozen | 0.35381839 | 14.7601 | 0.362379 | 0.564528 | 0 | reference |
| heldout_shape_frozen | empty10 | 0.34347615 | 14.8175 | 0.359665 | 0.561048 | 153736 | pass |
| heldout_shape_frozen | empty25 | 0.34935150 | 15.0352 | 0.349135 | 0.555885 | 352727 | pass |
| heldout_shape_frozen | guard10 | 0.34347615 | 14.8175 | 0.359665 | 0.561048 | 153658 | pass |
| heldout_shape_frozen | guard25 | 0.34898766 | 15.0342 | 0.349013 | 0.556006 | 350742 | pass |

Settings passing the original per-view gate for every recorded field: none. Thresholds were not selected separately for each validation image. These are validation diagnostics; a gate pass does not establish broad generalization.
