# Bounded appearance pilot

2026-10-19T14:57:25.856675+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74397 | 36520548 | 28.69203 |
| dense_dc_photo | 0.07621 | 0.05235 | 24.66114 | 9130137 | 32.75885 |
| dense_linear_photo | 0.07379 | 0.05069 | 24.76280 | 36520548 | 29.75738 |
| native_sh_photo | 0.07370 | 0.05041 | 24.83045 | 146082192 | 43.52884 |
| stock_continue | 0.06198 | 0.05100 | 24.71199 | 179559361 | 37.53440 |
| stock_fixed_background | 0.06236 | 0.05142 | 24.72333 | 179559361 | 45.94765 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T14:57:25.838117+00:00",
  "best_on_validation": {
    "variant": "stock_continue",
    "val_dreamsim": 0.06197965145111084,
    "test_dreamsim": 0.05099775791168213,
    "test_psnr": 24.711986541748047,
    "test_lpips": 0.2514422878623009,
    "parameters": 179559361,
    "seconds": 37.53439770080149,
    "peak_cuda_bytes": 5159143424
  },
  "go_to_replication": false,
  "reason": "Diagnostic controls/interventions only. No automatic architecture replication from this study."
}

```text
JobID|JobName|State|ExitCode
21571462|bounded_audit|COMPLETED|0:0
21571463|bounded_dense_photo|COMPLETED|0:0
21582719|bounded_dense_dc_photo|COMPLETED|0:0
21582720|bounded_dense_linear_photo|COMPLETED|0:0
21582721|bounded_native_sh_photo|COMPLETED|0:0
21582722|bounded_stock_continue|COMPLETED|0:0
21582723|bounded_stock_fixed_background|COMPLETED|0:0
21582724|bounded_summary|COMPLETED|0:0
```
