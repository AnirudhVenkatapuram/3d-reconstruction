# B2 discovery teacher and camera binding candidate

Owner: trainer integration worker. Date: 2026-11-07. Status: DRAFT_NOT_RELEASED.

`catalog.py` derives metadata-only, separately hashed t02/t04 binding drafts
from completed discovery CPU audit 22611991 and the earlier token-header audit
22555695. They enumerate 85 and 255 fitting stems respectively, resolved
canonical RGB and token-cache files, historical byte hashes, token shape,
teacher snapshot/files and disjoint held-out stems. File stat identities were
recorded when the drafts were made. **No large RGB, NPZ or teacher bytes were
rehash-read while making these drafts.** Historical token extraction still lacks
an independently verified teacher-weight hash; tokens serve only as the
matched-GT feature-branch gate in this recipe.

`runtime_binding.py` adds a fail-closed scope after native prefix verification
and before teacher/route wrappers. It requires the actual trainer's train
filenames and `_idx_to_stem` map to agree with the catalog, the exact
source-locked `FeatureCache` type/root/entries and resolved per-stem paths,
fitting-only stems, locked file stat identity, the exact source-locked VGGT
class/snapshot path, lazy teacher, frozen/eval/no-grad teacher parameters and
consistent teacher object. Each lookup rechecks the actual cache object, entry,
camera index/stem and token tensor shape. The existing fitting-only guard then
checks batch index, matched-GT target and live render-gradient path. Exact
resident teacher weight identity and real runtime mapping still require the
gated actual trainer/GPU test; path and stat checks do not prove those facts.

The copied candidate provider requires a source-locked catalog whose current
CPU byte-audit flag and audit provenance are present; the current draft
catalogs fail that requirement. The copied probe and provider retain their
`PROBE_IMPLEMENTATION_READY=False` and `PROVIDER_IMPLEMENTATION_READY=False`
blocks, and the launcher authority is unset. No existing frozen provider,
probe, input or historical result was edited.

Seven CPU binding tests passed, including camera/stem, cache/teacher class and
object substitution, missing/wrong token shape, changed files, metadata-only
catalog refusal, synthetic byte rehash, and composition with the real installed
gsplat DefaultStrategy/Nerfstudio callback types plus fake teacher/raster.
Three copied provider fake-config tests passed. The actual pinned FeatureCache
class and its existing indexes passed metadata checks for all 85/255 stems
using synthetic dataset mappings; that is not an actual trainer camera mapping
or new byte verification. Shell syntax and Python compilation passed.

`verify_bytes.slurm` and `INPUT_LOCK.sha256` are prepared for a standard CPU,
ml_at_uva, one-CPU/2-GB/30-minute job. The worker checks it has no GPU and
rehashes the exact listed fitting RGB/guide files plus teacher files, with
before/after stat checks and exclusive per-job receipts. It preserves failures
and outputs verified catalog drafts, not a B1 decision. It has not been
submitted. The stat lock includes device/inode identifiers, which could differ
across nodes or shared-filesystem mounts; such a mismatch fails closed and
would need investigation, not a silent exception.

Smallest useful next actions: the master can review the CPU rehash lock and
submit the CPU audit if not redundant with its already-approved data-lock
workflow, then independently review/pin the resulting exact catalogs and
integrate this new provider/control/probe version into the final source lock.
Before a real B2 probe, B1 still requires complete B2/B3 source/runtime/data
locks and executable drivers, fixed row-level manifests/tolerances and
contrast/analysis rules, CPU correctness receipts, fixed external scene/split
identities and provisional B4/B5 specs, teacher/context/exposure checks and a
written master B1 PASS. Detailed external-scene loader/camera/mask/exposure and
byte audits are deferred to the explicit pre-B4 gate per the root amendment.
GPU-native state restoration, teacher weights, renderer gradient parity and
runtime feasibility remain prospective *post-B1 correctness* checks; a CPU
catalog cannot establish them. The centralized scheduler/accounting and B1
correctness caps remain in force.

No job was submitted, no actual trainer was set up, no GPU used, no quality
scored and no scientific phase released.
