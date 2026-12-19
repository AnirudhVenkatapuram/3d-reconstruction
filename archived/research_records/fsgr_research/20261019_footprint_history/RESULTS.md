# Bounded appearance pilot

2026-10-19T15:56:51.490988+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74397 | 36520548 | 28.69203 |
| full_native_reference | 0.06236 | 0.05142 | 24.72333 | 179559361 | 45.94765 |
| anchored_reference | 0.06169 | 0.04931 | 24.79673 | 170429224 | 36.44567 |
| native_8_warm | 0.06273 | 0.04900 | 24.87630 | 24347032 | 29.79405 |
| native_8_cold | 0.06524 | 0.05132 | 24.82520 | 24347032 | 24.25550 |
| footprint_4_cold | 0.06409 | 0.05037 | 24.91286 | 12173516 | 22.53578 |
| footprint_4_warm | 0.06238 | 0.04892 | 24.96360 | 12173516 | 20.21093 |
| native_4_warm | 0.06237 | 0.04898 | 24.96345 | 12173516 | 28.72470 |
| native_4_cold | 0.06404 | 0.05038 | 24.91384 | 12173516 | 23.37546 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T15:56:51.472332+00:00",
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
  "reason": "Diagnostic controls/interventions only. No automatic architecture replication from this study."
}

```text
JobID|JobName|State|ExitCode
21571462|bounded_audit|COMPLETED|0:0
21571463|bounded_dense_photo|COMPLETED|0:0
21582723|bounded_stock_fixed_background|COMPLETED|0:0
21584454|bounded_opacity_shape|COMPLETED|0:0
21584457|bounded_anchored_all|COMPLETED|0:0
21586854|bounded_footprint_4|COMPLETED|0:0
21586856|bounded_native_restart_8|COMPLETED|0:0
21589585|bounded_footprint_4_warm|COMPLETED|0:0
21589586|bounded_native_4_warm|COMPLETED|0:0
21589587|bounded_native_4_cold|COMPLETED|0:0
21589588|bounded_summary|CANCELLED by 7891890|0:0
```
