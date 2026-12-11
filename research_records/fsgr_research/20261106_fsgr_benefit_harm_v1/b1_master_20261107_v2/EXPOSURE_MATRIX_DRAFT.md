# Discovery and confirmation exposure matrix — draft, not a release

The intended rule is that target RGB is excluded from renderer fitting and
teacher context. Recorded source data and CPU checks are not proof that the
actual trainer enforces this rule. Fit/teacher/calibration/initialization are
separate exposure channels.

| Data or activity | Renderer fitting | Teacher context | Camera calibration / initialization | Status |
|---|---|---|---|
| t02 discovery | Recorded 85 training IDs; five validation and ten reporting IDs excluded in the split metadata | Historical recorded four-view contexts use training IDs; matched-GT feature target is intended to be computed live | Historical input and prefix recipe; exact upstream RGB exposures must be disclosed | CPU hashes/context check passed; real loader, restored queue and live teacher not verified |
| t04 discovery | Recorded 255 training IDs; 15 validation and 30 reporting IDs excluded in the split metadata | Historical recorded four-view contexts use training IDs; matched-GT feature target is intended to be computed live | Historical input and prefix recipe; exact upstream RGB exposures must be disclosed | CPU hashes/context check passed; real loader, restored queue and live teacher not verified |
| t02/t04 reporting views for A1 | Excluded from proposed new fitting according to split metadata | Intended excluded | In the same capture calibration pipeline; document exact source recipe | All 10 t02 and 30 t04 source photos appeared in separate historic target-included training manifests; subsets also occurred in historic scored/test lists. Prior selection/viewing influence remains unknown. This alone does not prove leakage to the new fit. |
| Six confirmation scenes | Prospective fixed training IDs only | Prospective training images only; not yet extracted/verified | Official supplied SfM registers held-out images, hence target-assisted calibration. Upstream sparse-point RGB exposure not independently reconstructed. | IDs fixed provisionally; actual loader/mask/teacher/camera/full-byte checks required before B4 |
| LPIPS/VGGT coefficient calibration | Sixteen predetermined fitting images, eight per campus capture, seed-42 step-1000 prefixes | Must use the same checked fitting image in live matched-GT feature path | Same prefix cameras; no calibration of held-out camera/image | Identity draft checked against training metadata; actual camera mapping/teacher/gradients not run |

Attention maps and token guides have different recorded origins. Historical
token-cache extraction lacked a pinned teacher weight digest, even though its
files and index were checked. The intended matched-GT path recomputes target
tokens live and uses cached tokens as a branch gate; this must be verified on
the actual model. The current teacher model/config files match pinned digests,
which does not establish the historical cache extractor's weight identity.

The full audited history and limitations are in the active base's
`b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json`, the preserved
initial failure and lock-change note, `b1_exposure_processing_20261107/`,
`B1_CAMERA_CONVENTION_20261107.json`, and `TRACK_A1_DESIGN_20261107.md`.
No data gate or scientific phase is released by this draft.
