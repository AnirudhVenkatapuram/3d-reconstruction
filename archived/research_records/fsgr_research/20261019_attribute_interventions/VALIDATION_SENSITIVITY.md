# Validation sensitivity

The original validation mean remains the selection metric. Per-view deltas diagnose concentrated gains; they do not introduce a new split or establish independent-scene evidence.

| Variant | Mean DreamSim | Improved views | Largest gain view | Share of summed gain |
|---|---:|---:|---|---:|
| dense_photo | 0.0746198 | 5/5 | image_000088 | 58.8% |
| full_native_reference | 0.0623639 | 3/5 | image_000090 | 94.9% |
| color_only | 0.0760128 | 4/5 | image_000090 | 111.3% |
| opacity_only | 0.0726460 | 4/5 | image_000090 | 74.8% |
| shape_only | 0.0737987 | 4/5 | image_000090 | 88.2% |
| centers_only | 0.0784440 | 2/5 | image_000088 | — |
| geometry_only | 0.0650995 | 4/5 | image_000090 | 90.9% |
| all_attributes | 0.0623629 | 3/5 | image_000090 | 94.9% |

Shares can exceed100% when regressions on other views offset the largest improvement. Leave-one-out means and all per-view scores are saved in per_view_validation.json. These diagnostics do not establish generalization or statistical significance.
