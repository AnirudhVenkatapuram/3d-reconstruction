# U3 CPU-only candidate: replay × feature and local parent choice

Status: preparatory code only; U2 is not released or complete, U3 is NOT_RELEASED. No GPU, scientific, or scheduler jobs were submitted. No child spec, scientific finding or real donor tape is created by this work. The only `launch` entry fails unconditionally.

`u3_design.py` constructs the planned 32 replay rows (t02/t04 × seeds42/43 × U2 Z/A repeat0 donor × feature off/on × two execution repeats), explicitly marks replay oracle and disallows map reinjection. It derives the first actual event at/after 3000 and 10000 from a frozen event-step list and constructs the planned 40 local fork rows (4 cases × two event states × five gradient/repeat/aligned/shifted/uniform arms). Actual event lists and U2 donor source/output hashes are not yet frozen.

`validate_donor_tape` validates pinned manifest bytes, path-safe mask files, mask hashes, bit lengths, selected counts/padding, phase and typed operation population trajectories, and recorded Python/NumPy/CPU/CUDA RNG signatures. It does not perform actual replay or compare camera/optimizer/teacher states. Its count arithmetic assumes the existing two-child split is net +1; pin and validate actual gsplat configuration before use. `choose_local_branches` uses the isolated v1 exact typed-growth selection to generate five same-state clone/split masks, with deterministic repeat and explicit uniform RNG seed, disjoint eligible pools and fail-closed shortages. It does **not** implement pruning, shared descendant-slot correspondence, actual gsplat operations or training; it cannot prove a full equal-count event by itself.

`frozen_topology_replay.py` is byte-identical to the historical R2 tape implementation, SHA-256 `2d8f8f3fad910c237920e7451efe7d0ee2670edd2ebc9cb81f16b64c2f074a65`. A CPU synthetic test records and replays a mask across deliberately different toy feature gradients; this tests the real tape class with a fake operation, not the real strategy/rasterizer or scientific feature loss.

## Guided donor recorder issue and candidate

Historical `TopologyTape` calls `native_shadow` during recording and fails on any difference between its native masks and recorded masks. A genuine U2 A-guided donor can change growth masks, so directly recording A with this native shadow can legitimately fail. Do not bypass or suppress the mismatch check.

`guided_shadow.py` implements a scoped candidate shadow mirroring the uncapped frozen `FeatureSteeredStrategy._grow_gs` (source SHA-256 `425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b`): same grad/count, saliency average, modulated threshold, size classes and forced screen split. It rejects capped or invalid/missing/nonfinite state. The scope requires the versioned topology module's exact SHA, binds only the expected strategy object, replaces its *shadow provider* only during the scope, delegates pruning to the original native shadow and restores the provider on exit. `TopologyTape.operation`'s original mask-difference assertion remains active; a synthetic deliberately wrong duplicate mask is rejected. This is a source mirror, not proof the actual GPU strategy produces matching masks across all event paths.

Eight CUDA-hidden CPU tests pass:

```bash
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/u3_candidate_v1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/qzf7nj/.conda/envs/ns2/bin/python -m unittest -v test_guided_shadow test_replay_reference test_u3_design
```

They cover fixed row matrices/donor and event selection, equal-count parent masks and repeat, tape hash/tampering, synthetic feature-on/off tape replay, guided thresholds/forced split, rejected tampered mask and scoped source/strategy identity. They do not validate actual event state or outcomes.

## Required before any future U3 release

- Integrate versioned tape recording into U2 Z and A repeat0 with actual teacher/map and all operations; compare guided shadow against real selected masks and native pruning for every refinement, including strategy/source versions, callback ordering, masks, ancestry, split RNG, inputs and full tape identity. Check the mirror's uncapped assumption; if it does not match actual path, fail the donor and do not drop the assertion or choose a better donor.
- Implement real full-history replay in one common wrapper and optimizer with feature off/on; preserve full checkpoint, scaler/scheduler, strategy, all RNG/camera queues, teacher context and first RGB/loss. Verify actual RNG/tape parity in both feature settings, not just toy gradients. Replay combines history identities/counts/order/RNG and cannot isolate single components or justify deployable claims.
- Implement the actual local fork worker, common eligible universe, mandatory operations, clone/split precedence and deterministic ties, shared typed counts including removal, parent/child-slot pruning correspondence, same split RNG and no fallback. Freeze further topology exactly 500 optimizer updates; check all five branches, selection overlaps, event discontinuity, held-out before/after images and invalid shortages. This candidate currently covers growth-mask selection only.
- Freeze task manifests/specs and input hashes, unique output paths, source/environment and camera/teacher exposure, correctness/Slurm/metrics/accounting receipts and phase caps. U3 depends on U1/U2 passing and a master U3 decision; no downstream scientific job may be queued in advance. Actual A6000 correctness and resource accounting remain required.

## SHA-256 at preparation

| File | SHA-256 |
|---|---|
| `u3_design.py` | `ac502c13d595d614ad3a1bac32e59be811bf09f1ef5b212509aa94855e50b0fd` |
| `guided_shadow.py` | `768afd32cde2b916bec506c3d348d025a2689e9c793520dc809b03a886066b08` |
| `frozen_topology_replay.py` | `2d8f8f3fad910c237920e7451efe7d0ee2670edd2ebc9cb81f16b64c2f074a65` |
| `typed_counts.py` | `9abab3447b825ecbe2561c8c0aeef051be672edc890076ce478125a17466ff61` |
| `test_guided_shadow.py` | `d2088b7117da00cc0a64621c9c3faa22febda987c579c568b5655ed67d6e6c41` |
| `test_replay_reference.py` | `d1800c5282dc7bdfc3f21859a1898fcf9cfc92c472f3790c32b81b728186778d` |
| `test_u3_design.py` | `5e34014322f85ef15c538b51ede572271271eb4d3cb0e384ef5c77498c6242fb` |
