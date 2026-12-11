# Candidate dynamic-map training hook — 7 November 2026

`map_training.py` supplies an outer model hook for a map-on trial, building on
the separate `TrainMapBinding` candidate and the source
`fsgr/research/attention_priority.py`. The outer hook captures the actual
training camera from `get_outputs`, binds its index and the current batch index
and feature-model stem before running the underlying loss, and rejects stale
render/loss pairings. After the underlying loss, it obtains current GT via the
model's own image conversion and background compositing, applies the same mask
and downscaling as the teacher/photometric path, and passes masked current RGB
and GT to the existing detached attention-error priority. It places the
render-sized priority in `model.info['saliency_map']` for the later ADC
callback. It does not set or mutate the token-cache guide.

`test_map_training.py` passes four CPU fixture tests. They execute the real
priority function (not a mock), compare the output to an independently invoked
masked-priority calculation, verify a spatially changed residual affects the
priority, check aligned vs shifted priorities, reject index mismatch before
loss, reject unverified geometry/strategy and reject stale renders. The initial
test assumed multiplying every error by the same constant would change a
rank-based priority; it failed correctly. The fixture was changed to alter the
spatial residual order; the full rerun passed. This was a fixture correction,
not a scientific outcome or a failed-and-retried GPU task.

The hook is an **uninstalled candidate**. Its caller must install the live
teacher/loss guard first and this wrapper outside that guard after the complete
restored-state probe. It must provide and pin independent, fail-closed actual
strategy and geometry guards; passing placeholder `lambda: True` as in CPU
fixtures is invalid in a real run. Verify the feature-steered strategy object,
0.25 coefficient, restored strategy state, info shape, callback order, map
sampling, batch/camera identity and absence of token/optimizer/RNG mutations.
If an exception occurs, abort the whole run; do not resume on partially mutated
model state. The map-off route needs its own correct, computation-matched policy.

The linked map binder supports only full-frame bilinear resizing. Neither the
geometry guard, exact camera transform, crop/pad treatment, training-image
exposure, deterministic final-pixel offset rule nor actual input hashes are
frozen here. The caller must establish them from audited data before use.
The initial legacy maps have already been inverse-padded; additional crop
handling cannot be assumed. Existing test offsets are illustrative only.

There is no real trainer, teacher, renderer, strategy callback, GPU, performance,
allocation or quality validation. `torch.unique`, per-map sorting and per-step
synchronization may be costly. No jobs were submitted by this worker. Old
artifacts and the original guide script remain unchanged.
