# B1 discovery teacher and prefix provenance audit

Owner: `/root/data_audit`. Date: 7 November 2026. Status: **READ-ONLY AUDIT
COMPLETE; SOURCE/TEACHER/PREFIX LOCKS NOT READY**. Scope: t02/t04 discovery
metadata, source and existing receipts. No held-out rendered images, test
metrics, fitting, GPU work, Slurm jobs or root/source edits. Parent owns B1
decision and subsequent implementation/correctness release.

## Existing prefixes and fresh metadata checks

The old R3 campaign exposes four candidate prefixes through
`local_artifacts/fsgr_research/20261105_reliable_allocation_v1/r3/campaign_v1/{t02,t04}/prefixes/seed{42,43}/paired_prefix.json`.
I opened and hashed each small metadata file, verified its referenced checkpoint
exists, and verified adjacent `sidecar.pt` exists. All four say step 1000 and
next step 1001. The recomputed metadata hashes equal those in the old unreleased
`u1/discovery_lock_draft_v1/DISCOVERY_ROWS_DRAFT.json`:

| Capture / seed | `paired_prefix.json` SHA-256 | Checkpoint / sidecar sizes, bytes |
|---|---|---:|
| t02 / 42 | `1b3fd659e0b3640442038cedf0db2359587cc9999f4262bc6b5105987af65b68` | 67,593,874 / 1,659,881 |
| t02 / 43 | `32d3f141a0cdfcfb95b4bbe08d21f632c29b15493fbc57ad38e23f5f20cc3041` | 66,803,218 / 1,637,801 |
| t04 / 42 | `b1c19e3d46c640e3ac57b97c5d24174eaf2793dac0e5193165e8f07a3bc64159` | 94,447,762 / 2,436,137 |
| t04 / 43 | `28289ac48e714811f2129a146ce264ee3a5e782ac00459ca2f8d2406c3a48940` | 92,466,514 / 2,380,201 |

These are existence/metadata checks, not a fresh rehash of the checkpoint or
sidecar bytes and not a restored-state, optimizer, numerical or compatibility
test. The historic metadata carries expected binary hashes. Rehash the protected
checkpoint/sidecar and bind them to the finalized B1 campaign lock before use;
bulk rehashing belongs on verified CPU Slurm, not the login node.

Each historic metadata file contains `first_forward` keys `rgb`, `camera`,
`stem`, and `losses`, but no separate `photo_loss`. The prior source-based
audit at `u1/source_worker/paired_restore_v1/FROZEN_LOSS_DIGEST_AUDIT.md`
explains that `losses` is a digest of the **entire native returned loss
dictionary**, including photometric `main_loss` and other possible terms.
An exact match under the same native source/serialization supports equality
of the included main loss, but the old digest is not a separately hashed
photometric scalar. Never rename it as such or invent a value. If B2's child
spec requires a separate digest, record it in a new properly restored gated
first-forward receipt; retain and compare the old whole-dictionary hash.

The paired-restore candidate in the same directory (`DESIGN.md`, `restore.py`)
was tested with CPU mocks, not a real trainer or GPU. It still requires caller
integration for checkpoint load, optimizer parameter rebinding, strategy and
camera queues, Python/NumPy/Torch/CUDA RNG, scaler/scheduler, first native RGB/
loss and restored model caches. Earlier U1/U2 draft source hashes, prefixes and
receipts do not release the new B2 worker. The old config-only preflight
`u1/source_worker/config_preflight_v1/FINDINGS.md`, job 22555779, did not load
checkpoint/sidecar bytes, instantiate or train a Trainer, validate a GPU, or
verify teacher and masks.

## Teacher and cache provenance

The original genuine attention maps are at:

- `/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_heldout_attention_cache_v1/attention/`
- `/scratch/qzf7nj/wriva/fsgr_research/20261028_t04_heldout_attention_cache_v1/attention/`

The earlier `u1/source_worker/teacher_provenance_v1/FINDINGS.md` and
`HASH_RESULTS.json` report that CPU job 22555615 verified 85/255 training RGB
hashes, 85/255 attention NPZs plus their index files, and the current teacher
weight/config blobs. Recorded four-view attention contexts cover the respective
training stems with no overlap with their validation/reporting-test stems.
Those inputs are original aligned caches; they are inverse-padded and already
rank-normalized 518×518 saliency maps. Their use does not establish fresh
confirmation-scene teacher exposure, map-to-camera training integration,
shift correctness or complete source/input locks.

VGGT snapshot recorded in that receipt:
`/home/qzf7nj/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9`;
`model.safetensors` SHA-256
`f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`,
`config.json` SHA-256
`a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855`.
I did not rehash the 5 GB weight file; these are previous-job receipts.

The attention caches state `saliency_only=true` and
`perceptual_tokens_available=false`: they cannot themselves supply the full
token-bearing guide required by the current feature-loss branch. Historical
token caches are separately at
`/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_saliency_heldout_v1/cache`
and `/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_rank_t04_heldout_v1/cache`.
Prior CPU job 22555695 is documented by
`u1/source_worker/token_cache_audit_v1/FINDINGS.md` and `RESULTS.json`: index
and byte hashes matched 85/255 fitting stems, and NPZ headers report tokens
shape `(1369,2048)` float16 and saliency `(518,518)` float16. It checked schema,
not semantic values or actual current-trainer behavior. The historical token
extraction record names a snapshot path but lacks the original teacher weight
hash; current matching checkpoint bytes do not prove historical extraction
used those bytes.

The derived paired-growth guide hash audit covered **zero files** because path
alias spellings did not match. Its process-wide PASS applies to the enumerated
original cache/teacher/training-image entries, not the unenumerated derived
guides. New source/data locks must resolve aliases and assert nonzero expected
file counts, IDs, content hashes and train-only contexts, not infer coverage
from process exit. Preserve the original audit and its incomplete coverage.

## Actual current source behavior, read-only inspection

At `github/jhapl-nerf/fsgr/fsgr/model.py:211-225`, cache lookup chooses a
saliency-only guide when perceptual loss is disabled or beta nonpositive; it
loads a full guide when the loss is enabled with positive beta. Cache exceptions
are caught and the lookup returns no guide. In `model.py:277-302`, **even with
`perceptual_target_source=matched_gt`, the feature branch starts only if
cached `guide.tokens` is non-None**. On that path, matching fitting-GT tokens
are recomputed live under `torch.no_grad()` from the same masked/composited GT
and the rendered-image tokens are computed live with gradients. The cached
token values act as a branch gate, not the matched-GT target. Therefore neither
the saliency-only attention cache nor a token-cache hash alone proves a live
feature signal or correct teacher identity.

`fsgr/losses.py:136-145` silently makes the feature term zero if either tokens
tensor is missing. A new B2 implementation must fail closed on missing required
guide, tokens, teacher, camera mapping or feature gradients, rather than permit
a nominally feature-on arm to run as feature-off. `model.py:255-260` also
returns early to native loss when beta/feature is disabled under its stated
flags: plain beta=0 does not run the live graph needed for C00's execution sham.
Audit the actual B2 implementation, not only this historical base path.

Freshly computed SHA-256 for inspected current source files:

- `fsgr/fsgr/model.py`: `9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64`
- `fsgr/fsgr/feature_cache.py`: `be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8`
- `fsgr/fsgr/losses.py`: `f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4`
- `fsgr/fsgr/research/paired_state.py`: `e733bb8f134d1078953b3ef4a95577b8ac6e7857370f6d7ce714440e9b6ae6c0`

The current model/paired-state hashes match those listed in the prior U1
source audit. The other two are fresh identifiers, not a statement about their
historical versions. Dirty Git HEAD is insufficient; hash the entire actually
executed source and environment when B1 freezes.

## Concrete B1 / B2 gates

1. Prepare new B1 source/input/environment and exposure locks for the four
   common prefixes, actual train-view IDs, cameras, masks, original caches and
   teacher weights. Recheck bytes under CPU bookkeeping; preserve prior receipts.
   Pin the four step-1000 full-state checkpoint/sidecar identities and verify
   compatibility with native and the new wrapper before any scientific fit.
2. Implement and audit B2 C00/C10/C01/C11 so every controlled arm executes the
   same feature and extra-gradient computation, regardless of its assigned route.
   Explicitly separate (p,a) assignments without shortcutting beta=0. Verify
   batch image/camera/stem identity and that matched-GT's source is a fitting
   image after identical mask, composition and resize as its render.
3. Under gated GPU correctness on actual A6000, verify teacher weights/config,
   teacher frozen/eval state, nonzero feature gradient when expected, zero
   feature contribution when intended, restoration and first native RGB/loss,
   plus C10/C11 and C00/C01 same-state applied-gradient parity. Establish
   ADC-statistic extraction/order, numerical tolerances and intended differences.
   CUDA backend, AMP/scaler and callback identity must be actually exercised.
4. For B3 and later, independently validate exact final-image attention shift,
   normalization, masking, nonconstant content and changed selections. Map-off
   B2 cannot prove those map controls. Resolve the derived-guide alias issue.
5. Execute the predefined LPIPS-Alex gradient-norm calibration using only the
   B1-selected training images and specified seed-42 prefixes, in B2's shared
   correctness/preparation allowance, before B2 scientific outcomes; record all
   hashes and zero/nonfinite handling. It is not a quality sweep.

The legacy discovery lock index at `u1/master_draft_v1/DISCOVERY_LOCK_INDEX_DRAFT.json`
explicitly says `DRAFT_NOT_FROZEN_NOT_RELEASED`, and warns that old candidate
source changed after some draft hashes. The new B1 plan and source snapshots must
be written independently; old U2 paths and task IDs have no B2 release authority.

## Running jobs and limits

This worker submitted no jobs and did not inspect live scheduler state. Parent
must inspect `squeue` and `sacct -X` before any submission. No new quality
outcomes were examined. B1 remains incomplete; the parent must issue the phase
decision after all data, source, correctness-plan and novelty gates are met.
