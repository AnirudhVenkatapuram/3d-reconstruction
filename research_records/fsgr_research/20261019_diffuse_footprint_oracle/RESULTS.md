# Bounded appearance pilot

2026-10-19T16:03:07.838941+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74397 | 36520548 | 28.69203 |
| full_native_reference | 0.06236 | 0.05142 | 24.72333 | 179559361 | 45.94765 |
| anchored_reference | 0.06169 | 0.04931 | 24.79673 | 170429224 | 36.44567 |
| native_4_warm | 0.06237 | 0.04898 | 24.96345 | 12173516 | 28.72470 |
| native_8_warm | 0.06273 | 0.04900 | 24.87630 | 24347032 | 29.79405 |
| native_7_warm | 0.06147 | 0.04873 | 24.93115 | 21303653 | 25.98954 |
| native_11_warm | 0.06172 | 0.04904 | 24.83829 | 33477169 | 26.50732 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T16:03:07.800670+00:00",
  "best_on_validation": {
    "variant": "native_7_warm",
    "val_dreamsim": 0.06147433519363403,
    "test_dreamsim": 0.04872558712959289,
    "test_psnr": 24.931153297424316,
    "test_lpips": 0.24775865077972412,
    "parameters": 21303653,
    "seconds": 25.989544398617,
    "peak_cuda_bytes": 5138259968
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
21589586|bounded_native_4_warm|COMPLETED|0:0
21590273|bounded_native_7_warm|COMPLETED|0:0
21590274|bounded_native_11_warm|COMPLETED|0:0
21590275|bounded_summary|RUNNING|0:0
```
