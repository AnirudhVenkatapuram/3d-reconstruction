# Paper 2 FSGR job log (submitted 2026-09-09)

Account `ml_at_uva`, partition `gpu`, constraint `a6000`.

## Ablations A1–A4

### nested_100
| Variant | Precompute | Train | Metrics | DreamSim |
|---------|------------|-------|---------|----------|
| A1_sal_l1 | 19510491 | 19510492 | 19510493 | 19510494 |
| A2_densify | 19510495 | 19510496 | 19510497 | 19510498 |
| A3_perceptual | 19510499 | 19510500 | 19510501 | 19510502 |
| A4_full | 19510503 | 19510504 | 19510505 | 19510506 |

### interleaved
| Variant | Precompute | Train | Metrics | DreamSim |
|---------|------------|-------|---------|----------|
| A1_sal_l1 | 19510507 | 19510508 | 19510509 | 19510510 |
| A2_densify | 19510511 | 19510512 | 19510513 | 19510514 |
| A3_perceptual | 19510515 | 19510516 | 19510517 | 19510518 |
| A4_full | 19510519 | 19510520 | 19510521 | 19510522 |

A0 = existing Splatfacto metrics on each pack.

## HP sweeps (nested_100 only)
| Sweep | Precompute | Train | Metrics | DreamSim |
|-------|------------|-------|---------|----------|
| beta_0.05 | 19510539 | 19510540 | 19510541 | 19510542 |
| beta_0.2 | 19510543 | 19510544 | 19510545 | 19510546 |
| dens_1 | 19510547 | 19510548 | 19510549 | 19510550 |
| dens_4 | 19510551 | 19510552 | 19510553 | 19510554 |
| sal_0.5 | 19510555 | 19510556 | 19510557 | 19510558 |
| sal_2 | 19510559 | 19510560 | 19510561 | 19510562 |

Duplicate nested A1–A4 from a second submit (19510523–538) were **scancel**’d.

## After completion
```bash
cd github/jhapl-nerf
python wriva_work/scripts/aggregate_fsgr_paper2.py
```
