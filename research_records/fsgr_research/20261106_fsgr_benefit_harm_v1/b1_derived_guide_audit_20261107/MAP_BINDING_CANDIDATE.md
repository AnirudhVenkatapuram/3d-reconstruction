# B3 map binding candidate — CPU preparation only

`map_binding.py` loads the historical per-stem `aligned`/`shifted` NPZ format,
verifies the pinned file bytes and historical histogram, and binds it to an
exact ordered list of fitting stems. Each call requires matching camera index,
batch index and model-resolved stem. It resizes the aligned map to the current
render with bilinear interpolation and `align_corners=False`; the shifted null
is a `torch.roll` of this final map with explicitly supplied integer offsets.
It checks non-null manipulation and exact final-map histogram preservation.
It neither touches the token guide nor asserts that token provenance is known.

Four fixture tests pass (`python -m unittest -v test_map_binding`). A bounded
CPU check opened `image_000001.npz` for each t02/t04 from its historical
manifest, checked the manifest hash and passed both routes at a synthetic
19-by-23 render with illustrative offset (1,2). This sample is not evidence
that all files, actual views, or real crop policies are valid and does not
select experiment offsets.

Integration and freeze requirements:

1. Bind the exact real `train_dataset.image_filenames` order and map manifest
   from the independently checked data lock. Verify the image source and batch
   RGB/mask, not merely filenames. The class currently relies on its caller
   to supply the actual camera index, batch index and `_last_stem`.
2. Establish the actual image-to-map crop/resize chain. This candidate supports
   only full-frame resizing; it must not be used if training crops, padding,
   distortion, masks, or camera/image conventions require a different transform
   without a separately specified, checked implementation.
3. Freeze deterministic per-view offsets in final-render pixel coordinates
   before outcomes. The old archived shifted map was shifted *before* resizing,
   so it is checked as historical evidence but is not substituted for the
   requested shift-after-resize null. The synthetic (1,2) offset is not proposed
   as an experiment setting.
4. Wire the returned map into the existing `attention_error_priority` path with
   the actual composited and masked current fitting RGB; install its detached
   output in the strategy before the actual ADC callback. Check that every arm
   follows the same policy and ordering and that map-off is a true separate
   policy. A same-state GPU integration check is required.
5. Measure the cost of validation and current implementation. It sorts map
   values to verify exact histograms; repeated GPU sorting and host checks can
   be expensive. Any optimization needs a versioned review and renewed parity
   tests before source freeze. Do not assume historical runtimes include it.

This is preparation, not an actual training adapter, source lock, B1 PASS,
GPU correctness result, or evidence of an effect. The original guide files and
audit remain unchanged.
