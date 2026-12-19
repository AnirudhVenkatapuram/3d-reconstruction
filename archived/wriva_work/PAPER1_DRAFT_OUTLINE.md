# Paper 1 outline — WRIVA pose × renderer benchmark

Current manuscript: [Paper 1 draft and exports](../papers/paper1/README.md).
See also the [literature overlap review](../papers/paper1/literature_review.md)
and [artifact/protocol audit](../papers/paper1/protocol_audit.md), checked 19 October 2026.
The nested splits pass; the existing results remain pilot pipeline comparisons
pending harmonization of renderer settings and preprocessing.

## Claim

Calibration, rendering representation, and capture geometry **interact**. NeRF and 3DGS fail differently on the same outdoor views. Contribution is diagnostic (factorial + taxonomy), not a single winning method.

## Experiments

1. **3×2 factorial** — WRIVA / COLMAP / VGGT × Nerfacto / Splatfacto  
2. **Nested capture budgets** — 100 / 90 / 75 with locked val/test  
3. **Topology ablation** — interleaved holdout (separate from budgets)  
4. **Second capture** — `t04` varying-altitude track (same campus)  
5. **Failure taxonomy** — qualitative GT|prediction panels with operational tags  

Primary metric: DreamSim (`open_clip_vitb32`). FSGR lives in a separate writeup ([docs/paper2-fsgr.md](../docs/paper2-fsgr.md)).

## Tables

| Location | Content |
|----------|---------|
| `results/paper_table_nested_*.csv` | `t02` novel-view nested |
| `results/train_incl/` | `t02` scene recreation |
| `results/t04_train_incl/` | `t04` altitude stress |
| `docs/results.md` | Narrative summary |

## Suggested structure

1. Intro — outdoor site modeling; confound of pose vs renderer  
2. Related work — NVS benchmarks, COLMAP-free GS, WRIVA/ULTRRA, perceptual metrics  
3. Protocol — nested budgets, topology, train_incl, COLMAP train-only  
4. Results — factorial ladders + altitude coverage discussion  
5. Failure taxonomy — figures  
6. Conclusion — interaction findings; limitations (scene count, COLMAP coverage)
