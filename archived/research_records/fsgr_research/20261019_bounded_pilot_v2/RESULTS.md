# Bounded appearance pilot

2026-10-19T03:36:59.402423+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74396 | 36520548 | 29.53515 |
| dense_guided | 0.07437 | 0.05106 | 24.74380 | 36520548 | 147.16532 |
| random_sparse | 0.07724 | 0.05393 | 24.59001 | 3652056 | 146.29263 |
| utility_sparse | 0.07772 | 0.05386 | 24.57735 | 3652056 | 142.76488 |
| utility_sparse_photo | 0.07773 | 0.05383 | 24.57738 | 3652056 | 24.12048 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T03:36:59.348745+00:00",
  "best_on_validation": {
    "variant": "dense_guided",
    "val_dreamsim": 0.07437443733215332,
    "test_dreamsim": 0.05105866193771362,
    "test_psnr": 24.743795967102052,
    "test_lpips": 0.2516739711165428,
    "parameters": 36520548,
    "seconds": 147.16531973611563,
    "peak_cuda_bytes": 12488018432
  },
  "go_to_replication": false,
  "reason": "Replicate only if guided adapter beats base and matched photo control by >=2% on validation; one scene is exploratory."
}

```text
JobID|JobName|State|ExitCode
21570928|bounded_audit|COMPLETED|0:0
21570929|bounded_dense_photo|COMPLETED|0:0
21570930|bounded_dense_guided|COMPLETED|0:0
21570931|bounded_random_sparse|COMPLETED|0:0
21570932|bounded_utility_sparse|COMPLETED|0:0
21570933|bounded_utility_sparse_photo|COMPLETED|0:0
21570934|bounded_summary|RUNNING|0:0
```
