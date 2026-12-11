# Bounded appearance pilot

2026-10-19T15:05:16.177527+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74397 | 36520548 | 28.69203 |
| full_native_reference | 0.06236 | 0.05142 | 24.72333 | 179559361 | 45.94765 |
| opacity_only | 0.06935 | 0.04892 | 24.99997 | 3043379 | 22.81452 |
| shape_only | 0.06772 | 0.04956 | 24.98721 | 21303653 | 28.72523 |
| opacity_shape | 0.06273 | 0.04900 | 24.87630 | 24347032 | 29.79405 |
| geometry_only | 0.06265 | 0.04994 | 24.64226 | 33477169 | 32.82044 |
| color_only | 0.07373 | 0.05046 | 24.86269 | 146082192 | 43.30917 |
| anchored_all | 0.06169 | 0.04931 | 24.79673 | 170429224 | 36.44567 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T15:05:16.139574+00:00",
  "best_on_validation": {
    "variant": "anchored_all",
    "val_dreamsim": 0.061692678928375246,
    "test_dreamsim": 0.04931366443634033,
    "test_psnr": 24.796730041503906,
    "test_lpips": 0.24982932955026627,
    "parameters": 170429224,
    "seconds": 36.44567290041596,
    "peak_cuda_bytes": 5134976512
  },
  "go_to_replication": false,
  "reason": "Diagnostic controls/interventions only. No automatic architecture replication from this study."
}

```text
JobID|JobName|State|ExitCode
21571462|bounded_audit|COMPLETED|0:0
21571463|bounded_dense_photo|COMPLETED|0:0
21582723|bounded_stock_fixed_background|COMPLETED|0:0
21584452|bounded_opacity_only|COMPLETED|0:0
21584453|bounded_shape_only|COMPLETED|0:0
21584454|bounded_opacity_shape|COMPLETED|0:0
21584455|bounded_geometry_only|COMPLETED|0:0
21584456|bounded_color_only|COMPLETED|0:0
21584457|bounded_anchored_all|COMPLETED|0:0
21584458|bounded_summary|RUNNING|0:0
```
