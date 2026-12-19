# Validation sensitivity

The original validation mean remains the selection metric. Per-view deltas diagnose concentrated gains; they do not introduce a new split or establish independent-scene evidence.

| Variant | Mean DreamSim | Improved views | Largest gain view | Share of summed gain |
|---|---:|---:|---|---:|
| dense_photo | 0.0746198 | 5/5 | image_000088 | 58.8% |
| full_native_reference | 0.0623639 | 3/5 | image_000090 | 94.9% |
| anchored_reference | 0.0616927 | 3/5 | image_000090 | 87.8% |
| native_8_warm | 0.0627262 | 4/5 | image_000090 | 84.6% |
| native_8_cold | 0.0652380 | 4/5 | image_000090 | 84.1% |
| footprint_4_cold | 0.0640916 | 4/5 | image_000090 | 82.8% |
| footprint_4_warm | 0.0623794 | 4/5 | image_000090 | 79.5% |
| native_4_warm | 0.0623742 | 4/5 | image_000090 | 79.2% |
| native_4_cold | 0.0640444 | 4/5 | image_000090 | 82.8% |

Shares can exceed100% when regressions on other views offset the largest improvement. Leave-one-out means and all per-view scores are saved in per_view_validation.json. These diagnostics do not establish generalization or statistical significance.
