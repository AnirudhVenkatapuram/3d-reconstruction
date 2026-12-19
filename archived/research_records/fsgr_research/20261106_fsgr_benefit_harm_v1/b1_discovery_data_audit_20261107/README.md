# B1 discovery input audit candidate — 7 November 2026

Status: CPU Slurm audit prepared, **not submitted** by this worker. The audit
spec and B2 reference are drafts, not release authority. No scientific quality
metric, held-out image content or rendering is inspected.

`audit.py` checks the t02/t04 train, validation and reporting/test split
identities, frame coverage and duplicate stems; records main/subset transforms
digests; compares each subset camera record with its main frame; verifies actual
training RGB bytes and image dimensions against camera records and three source
provenances; verifies 4-view attention contexts contain only fitting stems;
rehashes the token cache and index; compares prefix metadata first-view stems;
and rehashes the current teacher model/config against existing pins. The 5 GB
teacher model and token archives require Slurm CPU, not a login-node bulk run.
Per-file details and explicit FAIL/ERROR are retained in an exclusive job-ID
receipt. `audit.slurm` uses ml_at_uva/standard and checks `LOCK.sha256`; master
must check source, budget, partition, squeue and sacct before deciding to submit.

Four small fixture tests passed, including RGB/token corruption, context
leakage, split overlap, camera dimension mismatch and path traversal. A separate
small metadata-only check found 85/5/10 t02 and 255/15/30 t04 split IDs; all
85/255 recorded four-view attention contexts agreed across three manifests and
contained fitting stems only. Token-index stems and provenance inventories
matched train IDs; prefix source-plan pack paths resolved to the same pack.
Attention checkpoint digest records matched the expected current checkpoint
pins. This metadata check does not replace the bulk hashes or attest historical
extraction behavior.

Concrete B1 gaps: B2's draft does not itself bind exact data paths, split-file
hashes, camera records or per-training-image hashes; this audit can provide
inputs to a later data lock, but cannot retroactively freeze the draft. The
current teacher is identified by byte hash; the old token extraction record has
only a snapshot path and cannot prove historical extraction weight bytes. The
script checks historical prefix source-plan input pins and each prefix's
recorded first-view stem; it does not independently prove that the checkpoint
was trained using those input bytes, reload checkpoint/sidecar state, or verify
actual batch/camera/teacher binding. Separate previous job 22608646 rehashed
the four checkpoint/sidecar pairs and teacher files but did not restore them.
Calibration and previously observed reporting-source exposure must be reported
separately. A successful audit is metadata/byte evidence, not B1 PASS.
