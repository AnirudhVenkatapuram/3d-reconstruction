# Corrected FSGR rerun with CUDA 12.8

Account: **ml_at_uva**. Source snapshot: `20261017_corrected_cuda128`.

The prior preflight **21501105 failed** during its three-step model smoke test:
the removed `cuda/12.4.1` module left `nvcc` unavailable, so gsplat disabled its
CUDA backend. Jobs 21501106–21501117 cancelled on their dependencies. None of
the six training runs started and there are no new DreamSim results yet.
The earlier VGGT RGB-gradient and saliency-registration checks did succeed
before the renderer startup failure.

The launcher now requires `gcc/11.4.0` and the available `cuda/12.8.0` module,
checks `nvcc`, sets `CUDA_HOME`, and verifies gsplat's compiled backend before
the guide check. Extension builds use a separate cache for this run, RTX
A6000 architecture 8.6, and four compilation workers. Miniforge is not loaded;
the existing ns2 activation helper is retained. GPU preflight results are
saved before the full model smoke test for diagnostic visibility.

## Submitted jobs

| Stage | Job ID |
|---|---:|
| GPU preflight | 21505144 |
| A0 Splatfacto train / evaluate | 21505145 / 21505146 |
| A0 FSGR control train / evaluate | 21505147 / 21505148 |
| A1 saliency L1 train / evaluate | 21505149 / 21505150 |
| A2 densification train / evaluate | 21505151 / 21505152 |
| A3 perceptual train / evaluate | 21505153 / 21505154 |
| A4 full train / evaluate | 21505155 / 21505156 |

All training depends on successful GPU preflight. Evaluation depends on its
own training job. Source, settings, split, cache, initialization recipe, and
metric protocol otherwise remain as in the corrected ns2 attempt.

Validation: CUDA 12.8's nvcc and toolkit path verified; submission tests 2/2
passed; shell syntax and `git diff --check` passed. The earlier complete
implementation suite passed all 51 tests. GPU execution is being checked.

The old submit wrappers forward here; accepted job IDs are reused so
reinvoking them will not duplicate these submissions. Historical source
snapshots, logs, and submission records remain unchanged.

Latest check: preflight 21505144 is running on udc-an25-24; all twelve dependent jobs are pending on dependencies. Preflight resources were reduced to 32 GB and 20 minutes via `scontrol` for backfill; the adjustment is recorded in `resource_updates.json`. Training resource requests are unchanged. GPU validation and DreamSim metrics remain pending.

Summary job **21505404** is queued on the standard CPU partition under ml_at_uva, dependent on all six evaluations finishing. It writes [RESULTS.md](RESULTS.md), comparison.csv, and per_view_comparison.csv when available. The report explicitly marks incomplete metrics rather than substituting historical results. At the latest check preflight was still compiling gsplat without reported errors.
