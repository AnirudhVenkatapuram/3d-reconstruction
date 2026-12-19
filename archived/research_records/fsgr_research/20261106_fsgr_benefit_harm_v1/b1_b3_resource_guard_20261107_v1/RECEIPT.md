# B3 map-on 5M population resource guard — candidate

Owner `/root/data_teacher`. Date 7 November 2026. Status: CPU TESTED CANDIDATE,
NOT RELEASED. No job, fitting, renderer GPU, or scientific quality execution.

This separate version is derived from `b1_b2_resource_guard_20261107_v1/` and
accepts only the B3 t02/t04 seed 42/43 repeat-0 map-on C00/C10/C01/C11/CS
task IDs with aligned/shifted contexts. It requires the source-pinned
`FeatureSteeredStrategy`, the predeclared 0.25 saliency coefficient and zero
model/strategy algorithmic `max_gaussians`. It checks the reviewed gsplat and
feature-strategy source identities, method origins/reference code, unique
native ADC callback, population lengths, and masks. It never changes masks,
thresholds or count policies.

The alias difference matters: feature `_grow_gs` dynamically imports `duplicate`
and `split` from `gsplat.strategy.ops`, while inherited default `_prune_gs`
uses `gsplat.strategy.default.remove`. This candidate guards both modules'
operation aliases and restores them on exit. They are global process changes;
the master must guarantee single-process/threaded access and safe callback
scope. An altered or nested alias is refused. Source-file and code checks do
not themselves attest every global, dependency, GPU binary or model state.

The guard writes an abort record through its provided durable sink and stops
before a topology operation whose projected population exceeds 5M. A sink error
is itself a hard failure. If splitting exceeds the cap after a prior duplicate
succeeded, the partially mutated trainer must be discarded and the full
failure accounted for. Counts/timing/cost and every failure remain outcomes;
the resource abort is not a scientific negative or an algorithmic count cap.

Eight CPU tests passed with CUDA hidden, real installed gsplat operations,
Nerfstudio callback objects, and the source-pinned feature strategy. They cover
duplicate/split/prune order and population, reduced test-only cap aborts,
partial duplicate then split abort, sink failure, wrong phase/strategy/cap/
coefficient, class-method mutation refusal, and route adapter install order.
One CPU composition fixture combined the actual attention-error priority,
candidate shifted/aligned map binding, guarded callback chain, a C10 route
adapter, fake projected raster and the real feature strategy through a
refinement operation; it checked ADC map capture/consumption and boundaries.
It does **not** use a real trainer, fitting data, live teacher or real CUDA
rasterizer, and geometry/strategy guards in that fixture are test placeholders.
It therefore does not establish complete callback/gradient parity or safety
on GPU. Code/test hashes are in `SHA256SUMS`.

Before a B3 release, bind immutable B3 source/config/data/offset identities,
fully restore training state, provide durable exclusive sinks and global GPU
accounting, verify map and teacher contexts and actual crop/masks, then test
the composed resource/map/teacher/route callbacks on a real A6000 at a restored
state and through actual growth under the authorized correctness allowance.
Test all relevant routes and both contexts; measure overhead. No result here
passes B1/B2 or authorizes B3 jobs. Future B4/B5 engine/objective configurations
need their own source and operation audit, rather than assuming this guard fits.
