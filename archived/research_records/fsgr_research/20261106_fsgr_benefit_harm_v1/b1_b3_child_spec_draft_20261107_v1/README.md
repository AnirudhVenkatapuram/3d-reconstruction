# B3 child specification draft — 7 November 2026

Owner `/root/data_teacher`. Status: **DRAFT_NOT_FROZEN_NOT_RELEASED**. No B3
scientific outcome, GPU job or release. `B3_CHILD_SPEC_DRAFT.json` is a
reproducible planning copy of the current B3 40-row ledger: t02/t04 × seeds
42/43 × aligned/shifted × C00/C10/C01/C11/CS, repeat 0. It embeds the four
seed-specific prefix metadata pointers and hashes and references existing CPU
input, guide, configuration and candidate-component receipts by digest. These
references are not new release locks; the B2 configuration audit did not
construct or validate a map-on B3 task or CS route.

Current input evidence records t02 85/5/10 and t04 255/15/30 train/validation/
test IDs. The source transforms hashes are t02
`80d610d47b9200206e348cbdb3ad809a7d6f07273988078bfc1dc3d62ee02f8c` and t04
`dc944f358a9cd1250aca40e887a99ca4071d0aee39766a677d1c247612f963e4`.
CPU receipt 22611991 checked fitting RGB, token-cache and context metadata; its
test/lock files changed during execution as disclosed in the pinned incident
record. Guide audit 22611778 covered 85/255 derived guide hashes and IDs. These
do not prove runtime teacher, crop, batch, camera, or actual strategy behavior.

The B2-only config receipt records canonical fitting packs and the token caches
`20261027_wriva_saliency_heldout_v1/cache` for t02 and
`20261027_wriva_rank_t04_heldout_v1/cache` for t04 under
`/scratch/qzf7nj/wriva/fsgr_research/`, and the frozen VGGT snapshot path in
the B2 draft. Actual B3 map-on `FeatureSteeredStrategy` and CS construction,
correctness and source identities remain open. The input audit does not prove
the original token extractor used today's teacher-weight bytes.

CS is a global projected-gradient magnitude control: at a common rendered
training view, compute k = norm(combined projected vector) / norm(RGB projected
vector), over the same visible candidates, and use k times RGB for the direct
growth statistic while applying the combined parameter gradient. Both norms
zero means k=1; only RGB norm zero must fail. This is not a same-count policy.
The signed/absolute accumulation order, scaler, callback and feature gradient
must be verified on real hardware before interpreting CS.

The aligned and shifted maps use the same predeclared policy except for a
cyclic final-render shift `(H//2,W//2)` before the current-error rank product.
Shifted is a discovery null and must not become the final primary condition
based on quality. Map-off C00/C10/C01/C11 effects reuse B2 repeat averages;
there is no CS map-off discovery fit. Gaussian counts and costs remain outcomes.

The 44 GPU-hour B3 ceiling includes 4 hours of probes/preparation and up to 40
hours for fits/scoring, with 1 hour per fit including scoring and at most two
project GPUs globally. Historic feature fits took roughly 12 allocated
GPU-hours each under older settings; the B3 path is not measured. Abort at the
cap rather than silently altering training or selecting favorable outcomes.

`python -m unittest -v test_draft` passed four tests. The draft-structure check
passes; the release-check has **121 issues**: 120 null row source/input/child
hashes and no master release decision. The checker only validates structure,
digest syntax and candidate evidence-file bytes. Even if those fields were
filled it cannot replace the ordered B1/B2 gates, B3 correctness, resource
accounting or the master's written decision. No task or hash here is authority
to submit work.
