# U1 source audit — 2026-11-06

Scope: read-only source inspection; no fits, probes, or test outcomes. Paths below are relative to `github/jhapl-nerf/fsgr/`. Git HEAD is `7b23eefc710032a5151ad9688b456d2aeb85d20b`, but many source files are modified/untracked, so HEAD alone is not an identity. Hashes below are SHA-256 of files inspected, not an approved campaign snapshot. No control has yet passed U2/U3 correctness.

## Feature and execution controls

* `fsgr/model.py:255-296` returns native loss early with disabled beta and no weighted L1; feature tokens only execute for enabled positive beta and an available guide. Thus ordinary beta=0 is not a live-graph sham. `scripts/complete_component_interactions.py:25-40,68,111-114` has a historical prototype that runs beta=1e-5 graph and multiplies the resulting perceptual scalar by zero, then checks zero RGB gradient. Adapt it rather than treating plain beta=0 as S. Its historical check is not a demonstration of parity with U2's required extra backward computations.
* `fsgr/losses.py:81-103,118-153` uses mean cosine distance plus mean squared token difference; beta multiplies that scalar, rather than the distinct `normalized_feature_error` residual-guidance objective (`model.py:369-419`). `scripts/complete_component_interactions.py:16-18,68-80` confirms 1e-5 was used with the original feature objective, while `run_canonical_components.py:18-23` has older 0.1 settings. Pin objective, token layer/size, preprocessing and precise beta, do not silently mix objective definitions.
* `model.py:270-296,514-529` recomputes matched GT tokens with identical mask/composition and resized input, then computes predicted tokens with gradient. `run_canonical_components.py:310-365` audits frozen teacher, RNG, RGB feature gradients, and matching target. The fallback in `losses.py:139-144` silently supplies zero if tokens missing: U2 must instead fail missing guide/feature explicitly and verify actual frozen teacher and nonzero feature gradients.
* No audited U2 F/R implementation was established. Implement F and R with identical forward, total loss and photometric extra backward work on both; preserve optimizer, scaler and strategy state, substitute only density statistics in R. Verify both parameter gradients and loss at the same restored state and demonstrate projected-means ADC statistic separation before any optimizer update. S must execute the same extra gradient work, maintain zero applied feature gradient and verify no unintended state mutations. Continuous gradient parity after histories diverge is not expected.

## Map and allocation

* `fsgr/research/attention_priority.py:31-129` builds a detached rank(attention) × rank(pooled current RGB L1 error), reranked and resized; it suppresses zero-error patches. This is not an unnormalized raw product. `scripts/paired_shift_study.py:199-209` applies identical training GT compositing/masking and detached maps. `feature_steered_strategy.py:58-95,126-169,175-203` bilinearly samples map at visible projected centers, accumulates saliency, and modulates growth threshold. Check all normalization, mask/resize, pixel conventions and count/visibility details in child spec.
* `fsgr/research/shift_controls.py:14-30` rolls cached 2D maps using provided historical offsets. `paired_shift_study.py:68-77` reads offsets from historical provenance and `:207` constructs/resizes priority downstream. This does not establish the new spec's half-width/half-height roll on the **final training-image attention map after crop/resize**, before error weighting. Implement/pin this order and quantify histogram, nonconstant content, shift displacement and selection differences; an ineffective shift cannot prove equivalence.
* `fsgr/research/quota_allocation.py:11-52,56-86` computes clone/split counts from the current branch's native threshold and forces mandatory screen splits. It only controls growth, uses `topk` (tie policy not declared), and does not prescribe removal counts or match independent final populations. It is not the U4/U5 donor-derived exogenous typed birth/removal schedule. Implement a schedule with operation order and exact counts, common valid candidate universe, deterministic ties, explicit disjoint masks, legal pruning correspondence and fail-closed behavior. Equal counts do not equalize footprints/cost. A forced split can overlap small clones in current code (`growth_masks`), so disjointness must be explicit; never pad an invalid mask.

## Replay and full state

* `fsgr/research/topology_replay.py:17-90` records packed operation masks and hashes and checks phase, step, population and Python/NumPy/Torch RNG signatures before/after operations. `:112-142` wraps gsplat duplicate/split/remove and growth/prune phases. Replay jointly prescribes operation identities, counts, order and split RNG; it is an oracle intervention. `scripts/topology_replay_pilot.py:8,43,70,98-103` used native, feature-off cases. Its existence alone does not establish the planned feature × replay cross: implement in a common wrapper and verify compatible source, state, feature-path RNG behavior and replay on both histories. Replay expects RNG to match exactly and must fail rather than alter random state silently.
* `fsgr/research/paired_state.py:41-85` captures strategy tensors, camera queues/sampler, cameras and Python/NumPy/Torch RNG; component digests include pipeline, optimizer, scheduler and scaler. `scripts/paired_shift_study.py:211-224` restores/checks, performs first forward, and restores again. This sidecar supplements checkpoint restoration; verify optimizer parameter rebinding, state digests, initial RGB and native photometric loss for all arms. The source does not itself certify a U2 branch or U3 event fork.

## Minimum integration checks

1. On a single restored state, compare N/Z first RGB and photometric losses; audit camera identity, masks and strategy paths. At common state verify F/R gradients, losses, optimizer state, scaler, camera and RNG equality, while verifying the intended ADC difference. Verify zero S gradient, nonzero F gradient, and teacher freeze.
2. Exercise and assert final-image shift transformation, distributions and distinct parent selections; preserve exact input/exposure hashes. Uniform/shift and guide normalization must retain their specified interpretation.
3. Test typed event counts and identity effects, including ties, forced splits, clone/split disjointness, descendant pruning correspondence, candidate shortage, and hard fail on illegal quotas. Verify no fixed-count claim from current-state quota.
4. Test recorded/replayed all phases, lineage, RNG, state and full count trajectories with feature on/off and shifted/aligned histories; handle RNG differences as a failed correctness check, not a quality rerun.

## Source identities

| File | SHA-256 |
|---|---|
| `fsgr/model.py` | `9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64` |
| `fsgr/feature_steered_strategy.py` | `425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b` |
| `fsgr/research/paired_state.py` | `e733bb8f134d1078953b3ef4a95577b8ac6e7857370f6d7ce714440e9b6ae6c0` |
| `fsgr/research/topology_replay.py` | `2d8f8f3fad910c237920e7451efe7d0ee2670edd2ebc9cb81f16b64c2f074a65` |
| `fsgr/research/quota_allocation.py` | `e6689cf35d86132d49b86c7681d2804903cd41e84e87866f9a277f5159cac03e` |
| `fsgr/research/attention_priority.py` | `65d62b8a4f69ef5ed9c14b5291260c05e3347dd77c67e4cb84c8444fc35f0410` |
| `fsgr/research/shift_controls.py` | `a82517c780c58a51ec490913203b0b1128aebf1273f61e28c0d6167c199da512` |
| `scripts/paired_shift_study.py` | `230299cb15d5a562a62c3db74df5f022d57145364d9b7a0944cb70e30acd13c3` |
| `scripts/run_canonical_components.py` | `0898d9047e8721e69898a61f990dd85b3e34ea3b9fd71450c7bb3c3ab3d7f4c4` |
| `scripts/topology_replay_pilot.py` | `e4bd4312e74a55d3b5ea41f222d4ab8e63fb48e042f5a219ce1a08f07e76d9a5` |
