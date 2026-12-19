# A1 candidate gate validator — 7 November 2026

Owner `/root/data_teacher`. Status: PREPARATION ONLY, no job submitted and no
release authority. The current A1 task draft has the intended 32 unique rows
and 32 unique B2 source IDs, matching the exact 2 captures × 2 seeds × 2 repeats
× 4 arms (N/C00/C10/C11); every source ID exists in the planned B2 ledger, and
the draft records that ledger's actual SHA-256. All 32 checkpoint, input and
spec hashes and all job/accounting fields are null, as expected for planning.
No scientific outcomes, metric files or image pixels were opened for this work.

`validator.py` defines a **provisional future evidence schema**. It requires:

* A master-pinned A1 lock, a completed B6 terminal decision bound to a passing
  B2 audit, and all 48 B2 route-discovery tasks accounted for as completed.
* A separately audited C10-vs-N validation gate that reports DreamSim, the
  fixed 0.005 threshold, both capture passes, two seeds and within-seed repeat
  averaging, with C00/C11 comparisons reported. It reads the gate's metadata,
  not validation metric values or images.
* Exactly 32 A1 rows mapped to the corresponding B2 tasks; SHA-256 for each
  actual checkpoint matches both its B2 audit and current bytes. It checks hashes
  of the reporting-ID manifest, mask manifest, scoring source, and metric
  environment manifest, plus a separate input/exposure verification receipt.
* Zero new-model train/teacher overlap with reporting views, historical exposure
  and calibration disclosure, no test-view fitting or teacher context, and no
  **new** target-dependent evaluation fitting. Existing target-assisted camera
  calibration must be accurately disclosed; it is not silently forbidden or
  relabeled as train-only.
* Complete GPU accounting and scheduler inventory. Requested A1 hours plus
  previously used A1 hours must fit 4h; A1 plus B6 must fit their shared 6h;
  total allocated plus requested must fit 324h. This includes the GPU probe.
* For a scientific scoring array, a separate passed, accounted A6000
  evaluation-only probe matching the frozen evaluation spec. The probe-stage
  check does not require a probe that has not happened yet.

The script takes `LOCK_JSON EXPECTED_LOCK_SHA256 NEW_RECEIPT_JSON` and writes an
exclusive receipt. It returns `CANDIDATE_CHECK_PASS_NEEDS_MASTER_DECISION`,
never a release or submission. Seven CPU fixture tests passed: missing/failed
gates, corrupt checkpoint, incomplete matrix, exposure leak, exceeded budget,
invalid lock, unaccounted probe and valid synthetic evidence. The 32 checkpoint
bytes may be large; an eventual real invocation belongs on an audited CPU
allocation, with separate scheduler/source/freshness checks by the master.

## Open dependencies and limits

No B2 scientific run, validation gate, A1 frozen evaluation/input/exposure
receipt, terminal B6 decision, or A1 GPU probe exists yet. The necessary future
receipt formats, trusted master lock, final immutable task IDs and accounting
adapter are not established by the current drafts. The script checks **metadata
attestations**, IDs, linked hashes and checkpoint bytes; it does not verify the
truth of an attested train/teacher exposure, recompute the validation screen,
read masks/image bytes, run metrics, authenticate authors, or independently
query Slurm. Existing B2/A1 draft schemas do not yet match this provisional
schema and must not be treated as missing-data passes. A live scheduler snapshot
can become stale; the master must perform a fresh pre-submission check.

The 32-row/48-source matrix corresponds to the current plan. If the master
prospectively freezes a smaller resource-feasible design, this checker must be
versioned and amended before outcomes rather than used to override that design.
The 0.005 is an engineering margin, not a human perceptual threshold. Historical
reporting photographs were exposed to older models; disclosed exposure does not
prove new-candidate leakage or prove that those results selected C10.
