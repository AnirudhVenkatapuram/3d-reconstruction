# Bounded appearance pilot

2026-10-19T03:42:54.899489+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05100 | 24.74396 | 36520548 | 28.54938 |
| dense_guided | 0.07457 | 0.05100 | 24.74382 | 36520548 | 163.04533 |
| random_sparse | 0.07752 | 0.05391 | 24.59004 | 3652056 | 163.12186 |
| utility_sparse | 0.07774 | 0.05385 | 24.57734 | 3652056 | 162.58599 |
| utility_sparse_photo | 0.07772 | 0.05386 | 24.57737 | 3652056 | 24.66157 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T03:42:54.875266+00:00",
  "best_on_validation": {
    "variant": "dense_guided",
    "val_dreamsim": 0.07457046508789063,
    "test_dreamsim": 0.051003950834274295,
    "test_psnr": 24.74381866455078,
    "test_lpips": 0.2516863450407982,
    "parameters": 36520548,
    "seconds": 163.0453335987404,
    "peak_cuda_bytes": 12488018432
  },
  "go_to_replication": false,
  "reason": "Replicate only if guided adapter beats base and matched photo control by >=2% on validation; one scene is exploratory."
}

```text
JobID|JobName|State|ExitCode
21571075|bounded_audit|COMPLETED|0:0
21571076|bounded_dense_photo|COMPLETED|0:0
21571077|bounded_dense_guided|COMPLETED|0:0
21571078|bounded_random_sparse|COMPLETED|0:0
21571079|bounded_utility_sparse|COMPLETED|0:0
21571080|bounded_utility_sparse_photo|COMPLETED|0:0
21571081|bounded_summary|RUNNING|0:0
```
