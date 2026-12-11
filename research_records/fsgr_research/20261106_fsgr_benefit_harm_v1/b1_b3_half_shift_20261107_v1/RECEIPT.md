# Prospective half-frame shifted map — 7 November 2026

Owner `/root/data_teacher`. Status: CPU TESTED CANDIDATE; NOT RELEASED. No job,
GPU, teacher inference, held-out quality, or new scientific outcome.

For a final rendered image of height H and width W, this policy resizes the
recorded aligned attention map to H×W using full-frame bilinear interpolation
with `align_corners=False`, then cyclically rolls the resulting map by
`(H // 2, W // 2)` pixels. This happens **before** the existing current-error
priority calculation. The shift preserves the final map's exact value histogram
and must produce a changed map; a null or periodic unchanged case fails rather
than masquerading as a spatial intervention. The historical archived
pre-resize shifted array is checked for source integrity but is not used as the
new null.

This policy was specified prospectively from the study design, independently
of quality results. It tests whether the spatial alignment of attention with
the current training image matters. It is a **discovery diagnostic null**, not
a primary condition, a semantic control, a method selected for better quality,
or permission to tune offsets after outcomes.

The candidate requires exact fitting-stem/file hashes and camera/batch/stem
identity, the explicit `full_frame_resize_bilinear_align_corners_false` policy,
and a caller-provided strict `geometry_verified=True` after a separate geometry
guard validates the actual camera/batch/render. The copied `map_training.py`
calls the map only after that external guard returns true. This flag is an
attestation by the caller, not proof of crop, distortion, padding, image-to-map
registration or masks. Unknown or cropped geometry must fail until a separately
audited transform is implemented. Mask/composite/current RGB are handled by the
existing candidate outer training hook; no token cache values are changed.

Four CPU fixture tests passed, including even/odd/one-pixel dimensions, exact
resize then roll, exact histogram, required spatial change, missing geometry,
wrong view, corrupt source, constant map, and ordering before the real
`attention_error_priority` calculation. A bounded sample of the t02/t04
`image_000001` training guide archives passed digest/format and map change at
a synthetic 19×23 render (shift 9×11). This sample does not attest the real
trainer's dimensions, crop, camera, or full guide coverage.

Source/test hashes are in `SHA256SUMS`. This candidate still lacks a real
geometry guard, source/input/teacher lock, trainer/callback composition, GPU
gradient/state validation and performance evidence. Exact per-step histogram
sorting can be costly; the whole path needs timing on the target GPU. Existing
map/resource/route tests cover older candidates and do not automatically prove
this new version works in that composition. No B1/B2/B3 phase is released.
