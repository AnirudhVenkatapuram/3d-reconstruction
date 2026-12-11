# U3 typed lineage and exogenous-count QA/QT CPU candidates

Status: preparatory CPU code only. No GPU, scheduler, quality or scientific job; no U3/U4/U5 release and no actual donor history. Original gsplat source inspected: `/home/qzf7nj/.conda/envs/ns2/lib/python3.11/site-packages/gsplat/strategy/ops.py`, SHA-256 `dd2d9b1c8ba5993115d23cc8d5e43153d03c4dcb5979297e2015eaae81b4828b`. In this implementation `duplicate` appends selected parents in ascending tensor index order; `split` retains unsplit population then appends first children of all selected parents followed by second children; `remove` keeps unselected entries. Split is 1→2 and therefore net +1 per parent. Those semantics are backend/version-specific and must be pinned in any later campaign.

`typed_lineage.py` is a CPU reference for a single event. It rejects malformed/disjointness/count violations, builds exact operation-order slots, requires a common prune slot universe across branches, uses one prespecified slot-scoring policy plus the union of mandatory removals, and maps the same chosen abstract slots to each branch's own current mask. If a mandatory base or slot does not exist in every branch or the quota cannot be met, it fails; there is no mask copying or padding. `persistent_lineages` uses parent identity, event and child role to propagate persistent lineage IDs after pruning and rejects collisions.

A `base:<id>` slot identifies the same lineage only when those IDs were established from a common pinned ancestry; a `clone:<ordinal>` or `split:<ordinal>:<child>` is an **operation-slot correspondence** and can refer to different parents in different branches. It is not the same physical lineage, geometry, capacity, Gaussian footprint or render cost. Scores for common slots must be fixed independently of quality before applying the event. This policy can change pruning relative to either native branch and must be reported as part of the diagnostic intervention.

`exogenous_controller.py` is a separate QA/QT CPU reference. It requires the SHA-pinned schedule and the exact prescribed native donor ID; it never selects counts from a guided branch. For each typed event, both independent fields must have the scheduled population and unique stable lineage IDs. Clone/split eligibility is the intersection by *exact lineage ID*, with disjoint types; the union of both forced-split IDs must be legal in both fields. Each branch's score can select different parent IDs only from this common universe. The prescribed clone/split counts must be feasible, or the event fails. Common prune slots are mapped to each branch's own post-growth array; persistent IDs are regenerated from real parent lineage rather than the abstract operation-slot names. Schedule identity/source and counts must be fixed before guided outcomes. The intervention does not guarantee matching footprints, visibility, effective representation or rendering cost.

## Tests and exact interpretation

With CUDA hidden, four synthetic `test_typed_lineage` tests and two `test_actual_gsplat_ops` tests passed. The latter run installed gsplat `duplicate`, `split`, and `remove` on CPU: they check actual array ordering and ancestry, exact typed populations, optimizer parameter/state-shape propagation, different selected parents with the same abstract prune slots, and equal CPU RNG states when split streams start at the same seed. This is not a CUDA, rasterizer, numerical equality, gradient, or full-training test. Ten tests passed across `test_exogenous_controller` and `test_typed_lineage`, including missing common lineage, mandatory-split, common prune quota shortages, wrong donor/hash, and distinct post-prune persistent IDs. No failure was hidden; no GPU work was run.

```bash
cd /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/u3_candidate_v1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 /home/qzf7nj/.conda/envs/ns2/bin/python -m unittest -v test_exogenous_controller test_typed_lineage test_actual_gsplat_ops
```

## Remaining feasibility and correctness limits

- Real U2 donor tape and U4/U5 native event schedules do not yet exist. The controller has not been connected to an actual strategy or generated any event from a real donor. It requires complete, predeclared typed counts/order, stable initial lineage IDs, RNG and descendant-state audit and source/input hashes. It does not itself record donor schedules or enforce a scheduler gate.
- As QA and QT evolve independently, shared lineage and eligible parent intersections may shrink; native mandatory split, prune or resource constraints may conflict or leave too few common parents/slots. This is a material feasibility risk, not a reason to pad, pair unrelated tensor positions, alter counts or silently remove forced events. Record the affected event/arm as an invalid intervention and stop the associated claim.
- The common-slot construction for independently evolved fields is a restrictive diagnostic policy. Source masks and individual coordinates cannot be transferred across fields. Implement stable lineage-key tracking in actual GPU state/optimizer operations and audit correspondence, operation ordering and per-event populations; variable numbers of children, renderer conventions or other backend changes invalidate this reference.
- U3 local fork still needs a complete pre-event snapshot/restore, growth/prune masks and screen-forced semantics, per-branch GT/camera/RNG/optimizer/scaler verification, split-randomness parity, a strict 500-step topology freeze and held-out before/after endpoints. No current code makes this a real worker.
- QA/QT GPU implementations need source/version parity, actual CUDA split RNG and optimizer-state checks, real common eligible universe/mandatory-prune checks, timing, counts and visual/metric exposure accounting. CPU-only tests do not establish CUDA numerical equivalence or scientific effects.
- More immediately feasible CPU preparation is source-level review of native event recording, task/lineage schemas and synthetic edge tests; it cannot establish real donor availability, cross-branch feasibility or release. A master decision and preceding phase gates remain required.

## Source hashes

| File | SHA-256 |
|---|---|
| `typed_lineage.py` | `b1829b5069225695ea9046a392d546ecd42ef649574540449760577e5361dba2` |
| `exogenous_controller.py` | `7175e7f88aa9ee6cde61507cb1bcc947bd54dd4b904465a6ad89c692707d846f` |
| `test_typed_lineage.py` | `0e1bb294cc4eb66f08df57f4be3caab4fb26e89973ce09eaf604c37391f230e8` |
| `test_exogenous_controller.py` | `85a218666fe3e42b3fb650c93121d6b929d94d29b614ace7e70773a5d3daa12b` |
| `test_actual_gsplat_ops.py` | `dfaf8c00ea182322a43b483540faacec44ba616faabf4d0be97e998d8659944f` |
