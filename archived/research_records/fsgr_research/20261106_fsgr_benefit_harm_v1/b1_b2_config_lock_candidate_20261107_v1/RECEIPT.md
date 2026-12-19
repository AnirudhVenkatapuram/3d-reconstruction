# B2 CPU-observed config fields and serializer candidate

Owner `/root/data_teacher`, 7 November 2026. Status: **SELECTED OBSERVATIONS
CANDIDATE; NOT FULL CONFIG; NOT FROZEN; NOT RELEASED**. No trainer setup,
scientific quality data, image pixels, job or GPU work occurred in this task.

`build_selected.py` verified the source hashes and links of the completed CPU
configuration audit 22612052, its audit spec and master receipt; it extracted
the exact **24 distinct capture/seed/arm observations** into
`SELECTED_CONFIG_OBSERVATIONS_CANDIDATE.json`. Each row preserves the fields
and source receipt **as recorded**, with a deterministic compact-JSON SHA-256
over those selected observations. All `full_configuration_sha256` and runtime
state hashes remain null; none is release authority. The digest includes row
identity and recorded source-receipt metadata and must not be interpreted as a
hash of the complete config or as proof of a route intervention.

The audit selected 22 fields: target and target-source path/hash; training pack;
checkpoint path; seed and iteration count; parser downscale; `use_absgrad`;
`max_gaussians`; guidance and density lambda; feature enable/beta/target/layer/
render size/period; feature-cache and VGGT paths; saliency-weighted RGB; and
reconstruction objective. Its source receipt separately includes checkpoint,
sidecar and prefix metadata hashes, source-plan/manifest/B2-draft hashes,
mixed-precision/scaler flags and hard-block declarations. These are observations
from CPU construction with CUDA hidden. The old inspector converted some absent
values to the literal string `"None"`; this extraction preserves that fact and
does not silently equate it to a runtime Python `None`.

Actual recorded targets: N uses `nerfstudio.models.splatfacto.SplatfactoModel`
from the ns2 Nerfstudio source (digest in each row); Z and C arms use
`fsgr.model.FsgrModel` from each capture's preserved `20261101_*` source
snapshot. The recorded fitting packs are `/sfs/weka/scratch/qzf7nj/wriva/
paper1_v2/splits/t02/heldout/100` and the analogous `t04` path. Feature arms
point respectively to `20261027_wriva_saliency_heldout_v1/cache` and
`20261027_wriva_rank_t04_heldout_v1/cache` under the WRIVA research root, and
the recorded VGGT snapshot. Exact full paths are kept in each row.

For every capture/seed, the four C-arm **selected config fields are identical**.
Their intended parameter/ADC differences come from a later route intervention,
which the CPU config audit did not install or execute. The labels in a source
receipt do not demonstrate a different applied route. Actual runtime model,
teacher, route, optimizer/strategy/RNG/cameras, rasterizer gradients, callback,
timing, exposure and outcomes remain unobserved by this audit.

`canonical_config.py` is a prospective executable serializer for a future full
nested configuration: it preserves dataclass type/fields, importable callable
identity, path strings, mapping keys/order semantics, list vs tuple, and exact
finite float values. It rejects opaque types, nonfinite numbers, non-string
mapping keys, unrepresented dynamic dataclass attributes, cycles, shared
container references and nonportable local/lambda callables rather than
silently dropping them. Source/environment byte hashes and runtime state must
still be locked separately. It has only been exercised on CPU synthetic objects,
**not** on the actual 24 configs.

One known issue precedes any full-config freeze: the existing constructor
defines `B2PausedTrainer` as a local class inside `prepare_b2.prepare`. A
strict importable-callable representation will reject that local target. A
separately reviewed version needs a stable, source-pinned, reproducible target
representation or a source-locked factory descriptor; do not replace it with
a misleading class name or silently drop it. The full config may contain other
unsupported types or shared references, which must be audited rather than
assumed absent.

Five CPU tests passed for the 24 receipt records, selected digest consistency,
rejected failures/duplicates/missing fields/identity changes, C-arm field
equality, and serializer ordering, changed values, local targets, dynamic
attributes, nonfinite values, cycles, aliases and opaque types. None of these
tests runs the constructor or grants B1 PASS, GPU access or scientific release.
