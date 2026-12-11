# LPIPS calibration training-view identity reconciliation

Owner `/root/data_teacher`, 7 November 2026. Status: **CANDIDATE, NOT FROZEN,
NOT RELEASED**. No GPU, job, model/checkpoint payload, image pixels or quality
values were read. This is metadata reconciliation, not execution authority.

`identity_lock.py` independently compared the 16 predetermined view entries
against the successful discovery audit result from CPU job 22611991 and its
separate master receipt. It verified evidence document hashes, each scene's
train/validation/test counts and disjointness, complete recorded training RGB
hash inventories, the fixed lexicographic rank rule, selected-view recorded
hashes, and the referenced attention provenance digest. It read and rehashed
the small seed-42 prefix metadata for each capture, checked step 1000 / next
1001, recorded checkpoint and sidecar hashes/paths against the audit, and
confirmed each recorded first-forward stem is in its fitting split.

The eight audited training ranks are t02 `[0,12,24,36,48,60,72,84]` and t04
`[0,36,72,108,145,181,217,254]`. `IDENTITY_LOCK_CANDIDATE.json` records all 16
relative fitting paths and their previously audited image SHA-256 values, plus
both prefix metadata identities. No image bytes or checkpoint/sidecar bytes
were reread here. Four CPU tests passed, including rank/order changes, held-out
substitution, mismatched image digest, split overlap, altered prefix metadata
and changed attention provenance. Test-only changes were made to in-memory
copies, never to historical evidence.

The candidate deliberately leaves all actual trainer camera indices and
runtime input hashes null. The metadata does not prove actual model camera/batch
identity, seed-42 optimizer/strategy/RNG restore, train-only teacher execution,
or LPIPS/VGGT gradients. Original job 22611991's test/lock change during
execution remains disclosed in the pinned master incident record. B1 has no
PASS decision and no calibration or scientific job is released by this work.
