# Results

Factorial benchmark on WRIVA outdoor scenes. **DreamSim** (`open_clip_vitb32`) is the primary metric. FSGR is a separate study outside the 3×2.

**Framing:** pose source × renderer × capture budget **interact**. Numbers below are directional summaries; CSVs under [`results/`](../results/) are authoritative.

## Protocols

| Protocol | Meaning | Comparable across budgets? |
|----------|---------|----------------------------|
| **Nested holdout** | Same locked val/test; train pool shrinks | Yes — same test stems |
| **train_incl** | Val/test stems also in `train_filenames` (scene recreation) | Yes within this protocol |
| **Topology: interleaved** | Different test placement | **No** — do not subtract vs nested tables |

```bash
python wriva_work/scripts/aggregate_nested_budget_tables.py
# train_incl / t04: pass --pack100/--pack90/--pack75 + --out-dir/--results-dir
python wriva_work/scripts/aggregate_fsgr_paper2.py
```

---

## Scene `t02` — novel-view nested holdout

Train pools 85 / 77 / 64; locked test `image_000091`–`image_000100`.

CSVs: [`nested_100`](../results/paper_table_nested_100pct.csv) · [`nested_90`](../results/paper_table_nested_90pct.csv) · [`nested_75`](../results/paper_table_nested_75pct.csv)

### Nested 100% (mean ± std)

| Row | Method | PSNR ↑ | DreamSim ↓ |
|-----|--------|--------|------------|
| 1 | WRIVA + NeRF | 15.30 ± 1.74 | 0.359 ± 0.122 |
| 2 | WRIVA + 3DGS | 14.23 ± 2.67 | 0.403 ± 0.174 |
| 3 | COLMAP + NeRF | 15.03 ± 1.95 | 0.334 ± 0.088 |
| 4 | COLMAP + 3DGS | 14.88 ± 1.63 | **0.276 ± 0.102** |
| 5 | VGGT + NeRF | 15.78 ± 1.27 | 0.351 ± 0.112 |
| 6 | VGGT + 3DGS | 14.78 ± 1.98 | 0.291 ± 0.152 |

### DreamSim ladder (same test stems)

| Method | 100% | 90% | 75% |
|--------|------|-----|-----|
| WRIVA + NeRF | 0.359 | 0.407 | 0.404 |
| WRIVA + 3DGS | 0.403 | 0.416 | 0.383 |
| COLMAP + NeRF | 0.334 | 0.333 | 0.336 |
| COLMAP + 3DGS | **0.276** | **0.296** | 0.330 |
| VGGT + NeRF | 0.351 | 0.358 | 0.356 |
| VGGT + 3DGS | 0.291 | 0.314 | **0.300** |

Under locked holdout, **pose × renderer interact**: COLMAP+3DGS leads DreamSim at 100%/90%; WRIVA+3DGS is not automatically best. Shrinking train 100→75 degrades COLMAP splat DreamSim monotonically; other rows move less smoothly.

Pose errors vs WRIVA: [`POSE_ERRORS_NESTED_100.md`](../wriva_work/POSE_ERRORS_NESTED_100.md).

---

## Scene `t02` — scene recreation (`train_incl`)

Same nested budgets; eval stems also appear in training. CSVs: [`results/train_incl/`](../results/train_incl/).

| Method | DreamSim 100% | 90% | 75% |
|--------|---------------|-----|-----|
| WRIVA + NeRF | 0.288 | 0.302 | 0.278 |
| WRIVA + 3DGS | 0.102 | 0.109 | **0.049** |
| COLMAP + NeRF | 0.287 | 0.290 | 0.279 |
| COLMAP + 3DGS | 0.113 | 0.120 | 0.053 |
| VGGT + NeRF | 0.235 | 0.288 | 0.305 |
| VGGT + 3DGS | **0.084** | **0.101** | 0.083 |

Dense recreation favors **3DGS** over NeRF by a large margin on this facade. Absolute DreamSim is much lower than holdout (easier task), so do not mix protocol numbers.

---

## Scene `t04` — varying altitude (`train_incl`)

Same-campus altitude-stress capture. CSVs: [`results/t04_train_incl/`](../results/t04_train_incl/).

| Method | DreamSim 100% | 90% | 75% |
|--------|---------------|-----|-----|
| WRIVA + NeRF | 0.596 | 0.615 | 0.598 |
| WRIVA + 3DGS | 0.217 | 0.220 | 0.184 |
| COLMAP + NeRF | 0.326 | 0.376 | 0.387 |
| COLMAP + 3DGS | **0.067** | **0.056** | **0.033** |
| VGGT + NeRF | 0.687 | 0.667 | 0.684 |
| VGGT + 3DGS | 0.401 | 0.244 | 0.374 |

**COLMAP coverage.** Incremental SfM on `t04` typically produces multiple disconnected models; export keeps the largest (~⅓ of train images registered into that component). COLMAP rows therefore evaluate a **registered subset**, not the full flight. Strong DreamSim on that subset coexists with incomplete coverage — useful evidence that pose source and capture geometry interact.

---

## Topology ablation (interleaved)

Different test stems from nested packs. Historical topology tables:

| File | Role |
|------|------|
| [`paper_table_7row_100pct.csv`](../results/paper_table_7row_100pct.csv) | Older contiguous / dense-style table |
| [`paper_table_7row_90pct.csv`](../results/paper_table_7row_90pct.csv) | Interleaved holdout (legacy “90%” label) |

Use these only for **topology** narrative. Do not treat “100% − 90%” as a capture-budget delta.

---

## FSGR study (outside the 3×2)

Matched WRIVA poses; ablations A0–A4 on `train_incl` vs interleaved. Primary finding: **plain Splatfacto (A0)** remains the best DreamSim on dense recreation; full FSGR (A4) and densify-heavy settings often worsen it. Some components change the dense↔missing-view gap without beating A0 on recreation.

| Variant | DreamSim train_incl | DreamSim interleaved |
|---------|---------------------|----------------------|
| A0 Splatfacto | **0.102** | 0.359 |
| A1 saliency L1 | 0.130 | **0.312** |
| A2 densify | 0.161 | 0.328 |
| A3 perceptual | 0.122 | 0.332 |
| A4 full FSGR | 0.201 | 0.339 |

Details: [paper2-fsgr.md](paper2-fsgr.md) · CSVs: [`paper2_fsgr_*.csv`](../results/).

---

## Key takeaways

1. **Pose × renderer interact** under locked holdout — winning cells change with capture budget and scene.
2. **Nested 100/90/75** is the capture-budget ladder; interleaved is a separate topology stress.
3. **train_incl** answers a different question (recreation) with much stronger absolute 3DGS numbers.
4. **Altitude variation** stresses COLMAP coverage; report registration rate with metrics.
5. **FSGR** is best read as a component / boundary study, not as a drop-in winner over Splatfacto.

## Failure taxonomy

See [failure-taxonomy.md](failure-taxonomy.md). Qualitative panels live under `$FAILURE_TAXONOMY_ROOT` (GT halves not shipped).
