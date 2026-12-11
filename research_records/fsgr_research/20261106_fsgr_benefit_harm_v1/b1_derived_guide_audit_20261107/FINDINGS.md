# B1 data/teacher and derived-map audit — 7 November 2026

Owner: `/root/data_teacher`. Status: CPU audit prepared, map integration gap
identified; neither B1 nor any scientific phase is released. No jobs submitted.

## Versioned audit

`audit.py` checks each historically listed derived map against its digest after
canonicalizing the old `/sfs/weka` and `/scratch` path spellings. It asserts
85/255 guide counts and matches guide stems to the input list recorded in the
original train-only attention provenance. Its exclusive output records all
expected and observed hashes. `test_audit.py` passes two fixture checks for
symlink aliases, tampering, zero coverage and unmatched IDs. This validates the
test's failure behavior, not the real files. Master owns the Slurm execution.

The previous job's zero-coverage derived-guide result remains preserved; it is
not retroactively made into a pass. A new pass covers bytes and recorded IDs,
not the teacher's behavior or the exposure of actual training batches.

## Map and feature cache compatibility

One existing derived guide from each capture was inspected by ZIP header only.
Both contain `aligned.npy` and `shifted.npy`; neither corresponding `guides/`
directory has an `index.json`. The current `FeatureCache` loader requires a
versioned index and NPZ keys `semantic`, `structural`, `saliency`, `attention`,
and `tokens`. The historical derived maps therefore cannot simply be passed as
the feature-cache directory. B3 needs an explicit, versioned map-to-training
binding or independently audited combined cache. It must demonstrate the
actual aligned/shifted manipulation and training-view mapping after transforms.

The original token-cache audit covered 85/255 stems and NPZ schema, and stated
train-only contexts; historical extraction checkpoint bytes were not pinned.
For `matched_gt`, those cached token values act as a branch-enabling gate;
the target is computed live from the current fitting image. Current teacher
weights were separately hashed, but actual loader, live frozen/eval teacher,
teacher-to-image identity, nonzero feature path and train-only enforcement
remain unverified. An attention-only cache has no token gate and cannot be
substituted silently.

## Batch/camera source observation

In installed Nerfstudio's `InputDataset.get_data`, batch `image_idx` is the
dataset index; `FullImageDatamanager.next_train` retrieves `cached_train` at
that index and sets `camera.metadata['cam_idx']` to the same index. This source
reading is consistent with the candidate guard's index assumption, but it does
not prove the actual harness uses the same datamanager or correctly restores
and binds camera queues. The executed source and real batch/camera matching
must be checked in the frozen worker.

## Remaining scope

The six external candidate train/validation/test lists had disjointness and
coverage checked in the prior data handoff; trainer split/mask enforcement and
teacher contexts remain unverified. For train and truck, camera scaling uses a
prospective documented convention with unknown original resize provenance.
Official SfM uses target images for camera registration, and point-cloud
construction exposure is not independently reconstructed. These caveats must
remain in the exposure lock and paper.

No existing frozen data or source was modified. The guide script and tests are
new isolated artifacts. No quality results were inspected, and no B1 gate was
decided by this worker.
