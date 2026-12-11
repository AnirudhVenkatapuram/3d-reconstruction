# Bounded appearance pilot

2026-10-19T04:03:47.406066+00:00

| Variant | Validation DreamSim ↓ | Test DreamSim ↓ | Test PSNR ↑ | Trainable parameters | Adaptation seconds |
|---|---:|---:|---:|---:|---:|
| audit | 0.07776 | 0.05386 | 24.56315 | 0 | 0.00000 |
| dense_photo | 0.07462 | 0.05101 | 24.74397 | 36520548 | 28.69203 |
| global_photo | 0.07801 | 0.05375 | 24.55566 | 12 | 26.37499 |
| coarse_photo | 0.07790 | 0.05402 | 24.57387 | 6144 | 135.75517 |
| uniform_photo | 0.07791 | 0.05384 | 24.59528 | 49152 | 76.08941 |
| random_refined_photo | 0.07790 | 0.05402 | 24.57407 | 8832 | 137.22758 |
| adaptive_photo | 0.07799 | 0.05430 | 24.56838 | 8832 | 188.39449 |

Selection uses validation only. Dense recreation view overlap is intentional. The frozen base remains in deployment; sparse adapter bytes are not compression savings. Costs exclude the shared base-training/allocation cost, which must be included in a final system comparison.

{
  "created_utc": "2026-10-19T04:03:47.376276+00:00",
  "best_on_validation": {
    "variant": "dense_photo",
    "val_dreamsim": 0.07461978197097778,
    "test_dreamsim": 0.05101446509361267,
    "test_psnr": 24.743966484069823,
    "test_lpips": 0.25166823863983157,
    "parameters": 36520548,
    "seconds": 28.692034320905805,
    "peak_cuda_bytes": 3222753792
  },
  "go_to_replication": false,
  "reason": "Spatial allocation must improve base, preserve dense/uniform quality, beat global/coarse/random controls, and reduce learned capacity. Validation only.",
  "selected_candidate": {
    "variant": "adaptive_photo",
    "val_dreamsim": 0.0779878854751587,
    "test_dreamsim": 0.05430457592010498,
    "test_psnr": 24.568382835388185,
    "test_lpips": 0.2537757396697998,
    "parameters": 8832,
    "seconds": 188.39448782987893,
    "peak_cuda_bytes": 3092278272
  },
  "checks": {
    "improves_base_2pct": false,
    "within_dense_1pct": false,
    "within_uniform_1pct": true,
    "beats_global_1pct": false,
    "beats_coarse_1pct": false,
    "beats_random_1pct": false,
    "reduces_trainable_parameters_100x": true
  }
}

```text
JobID|JobName|State|ExitCode
21571462|bounded_audit|COMPLETED|0:0
21571463|bounded_dense_photo|COMPLETED|0:0
21572019|bounded_global_photo|COMPLETED|0:0
21572020|bounded_coarse_photo|COMPLETED|0:0
21572021|bounded_uniform_photo|COMPLETED|0:0
21572022|bounded_random_refined_photo|COMPLETED|0:0
21572023|bounded_adaptive_photo|COMPLETED|0:0
21572024|bounded_summary|RUNNING|0:0
```
