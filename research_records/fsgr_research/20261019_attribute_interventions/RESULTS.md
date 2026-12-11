# Bounded appearance pilot

2026-10-19T14:57:25.944825+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74397 | 36520548 | 28.69203 |
| full_native_reference | 0.06236 | 0.05142 | 24.72333 | 179559361 | 45.94765 |
| color_only | 0.07601 | 0.05256 | 24.62254 | 0 | 0.00000 |
| opacity_only | 0.07265 | 0.05082 | 24.75694 | 0 | 0.00000 |
| shape_only | 0.07380 | 0.05350 | 24.66997 | 0 | 0.00000 |
| centers_only | 0.07844 | 0.05496 | 24.52022 | 0 | 0.00000 |
| geometry_only | 0.06510 | 0.05215 | 24.68819 | 0 | 0.00000 |
| all_attributes | 0.06236 | 0.05142 | 24.72333 | 0 | 0.00000 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T14:57:25.925969+00:00",
  "best_on_validation": {
    "variant": "all_attributes",
    "val_dreamsim": 0.06236293315887451,
    "test_dreamsim": 0.051422792673110965,
    "test_psnr": 24.723327255249025,
    "test_lpips": 0.2515434309840202,
    "parameters": 0,
    "seconds": 0.0,
    "peak_cuda_bytes": 3498969088
  },
  "go_to_replication": false,
  "reason": "Diagnostic controls/interventions only. No automatic architecture replication from this study."
}

```text
JobID|JobName|State|ExitCode
21571462|bounded_audit|COMPLETED|0:0
21571463|bounded_dense_photo|COMPLETED|0:0
21582723|bounded_stock_fixed_background|COMPLETED|0:0
21583346|bounded_color_only|COMPLETED|0:0
21583347|bounded_opacity_only|COMPLETED|0:0
21583348|bounded_shape_only|COMPLETED|0:0
21583349|bounded_centers_only|COMPLETED|0:0
21583350|bounded_geometry_only|COMPLETED|0:0
21583351|bounded_all_attributes|COMPLETED|0:0
21583352|bounded_summary|COMPLETED|0:0
```
