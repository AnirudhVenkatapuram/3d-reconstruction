# Bounded appearance pilot

2026-10-19T15:23:32.391762+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74397 | 36520548 | 28.69203 |
| full_native_reference | 0.06236 | 0.05142 | 24.72333 | 179559361 | 45.94765 |
| anchored_reference | 0.06169 | 0.04931 | 24.79673 | 170429224 | 36.44567 |
| resumed_8 | 0.06273 | 0.04900 | 24.87630 | 24347032 | 29.79405 |
| footprint_2 | 0.06552 | 0.04999 | 24.88781 | 6086758 | 22.48489 |
| footprint_4 | — | — | — | 0 | 0.00000 |
| footprint_8 | — | — | — | 0 | 0.00000 |
| native_restart_8 | — | — | — | 0 | 0.00000 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T15:23:32.342430+00:00",
  "best_on_validation": {
    "variant": "anchored_reference",
    "val_dreamsim": 0.061692678928375246,
    "test_dreamsim": 0.04931366443634033,
    "test_psnr": 24.796730041503906,
    "test_lpips": 0.24982932955026627,
    "parameters": 170429224,
    "seconds": 36.44567290041596,
    "peak_cuda_bytes": 5134976512
  },
  "go_to_replication": false,
  "reason": "Finite footprint pilot. Select the smallest qualified model using validation quality, per-view regressions and capacity; no automatic replication or novelty claim. Native restart/export/Jacobian integrity is audited separately.",
  "go_to_architecture_investigation": false,
  "selected_candidate": null,
  "quality_reference": null,
  "checks": {}
}

```text
JobID|JobName|State|ExitCode
21571462|bounded_audit|COMPLETED|0:0
21571463|bounded_dense_photo|COMPLETED|0:0
21582723|bounded_stock_fixed_background|COMPLETED|0:0
21584454|bounded_opacity_shape|COMPLETED|0:0
21584457|bounded_anchored_all|COMPLETED|0:0
21585388|bounded_footprint_2|COMPLETED|0:0
21585389|bounded_footprint_4|FAILED|1:0
21585390|bounded_footprint_8|CANCELLED by 7891890|0:0
21585391|bounded_native_restart_8|CANCELLED by 7891890|0:0
21585392|bounded_summary|RUNNING|0:0
```
