# Validation sensitivity

The original validation mean remains the selection metric. Per-view deltas diagnose concentrated gains; they do not introduce a new split or establish independent-scene evidence.

| Variant | Mean DreamSim | Improved views | Largest gain view | Share of summed gain |
|---|---:|---:|---|---:|
| dense_photo | 0.0746198 | 5/5 | image_000088 | 58.8% |
| full_native_reference | 0.0623639 | 3/5 | image_000090 | 94.9% |
| opacity_only | 0.0693543 | 3/5 | image_000090 | 85.7% |
| shape_only | 0.0677174 | 5/5 | image_000090 | 78.4% |
| opacity_shape | 0.0627262 | 4/5 | image_000090 | 84.6% |
| geometry_only | 0.0626519 | 3/5 | image_000090 | 90.1% |
| color_only | 0.0737318 | 5/5 | image_000088 | 54.2% |
| anchored_all | 0.0616927 | 3/5 | image_000090 | 87.8% |

Shares can exceed100% when regressions on other views offset the largest improvement. Leave-one-out means and all per-view scores are saved in per_view_validation.json. These diagnostics do not establish generalization or statistical significance.
