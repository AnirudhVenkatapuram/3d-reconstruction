# Discovery input audit v2 — scoped symlink recovery

Owner `/root/data_teacher`. Date 7 November 2026. Status: PREPARED, NO JOB
SUBMITTED. Original CPU job 22611952 remains an ERROR and is not overwritten.
It correctly rejected a path resolving outside the split pack, but that blanket
restriction did not account for the real input layout. The original receipt
still records that the teacher/config hashes matched before the failure.

The actual `images/image_000001.png` files in the t02/t04 split packs are
symlinks to the same-named images in the corresponding immutable-intended
`paper1_v2/canonical/t02/images/` and `.../t04/images/` directories. The source
canonical manifests record those canonical PNG file names and SHA-256 digests.
Their independently recorded manifest digests match prior exposure receipts.
For one fitting image per capture, this version checked the exact resolved
target and its digest against the respective canonical manifest. This bounded
sample is not the full input audit.

The versioned repair authorizes only a lexical path exactly of the form
`images/<name>.png`; it resolves that path and requires exact equality to
`<capture-specific-canonical-images>/<name>.png`, with no symlink escape in the
canonical target. It independently checks the canonical manifest's pinned hash
and the entry's image digest, in addition to the original train-only attention,
token and prefix-source input provenance. Token/cache paths retain the original
strict in-root rule. Cross-capture links, different names, `..` and absolute
paths fail closed. Five synthetic tests passed, including expected canonical
symlinks and prohibited same-directory wrong-name/path escapes.

`LOCK.sha256` pins this versioned script, tests, draft input spec, and batch
script. The master must inspect queue/accounting and recovery counts before any
submission. A successful rerun would establish only the recorded byte and
metadata checks; actual trainer/view/teacher behavior, checkpoint restoration,
historical token extraction weight identity and scientific outcomes remain open.
No test-view pixels, rendered outputs or quality metrics were inspected.
