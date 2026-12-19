# Half-shift, teacher, route, and B3 resource composition

Owner `/root/data_teacher`, 7 November 2026. CPU fixtures passed; candidate
only, no jobs or release. No scientific images, metric values or GPU used.

The separate `test_composed.py` imports existing versions without modifying
them and checks their source-file hashes: half-frame binding/training hook,
B3 resource guard, route contract/adapter, teacher guard and mock raster/teacher,
and pinned attention-error priority. Three test methods passed with CUDA hidden.

The main fixture covers **all five controlled routes** C00/C10/C01/C11/CS under
both aligned and half-shifted conditions. It installs the fitting teacher guard,
half-shift map hook, B3 resource guard, route adapter, then map ADC guard. It
checks the before-iteration/before-ADC/after-ADC order, confirms the feature
strategy's ADC callback receives the exact detached priority, performs a real
source-pinned `FeatureSteeredStrategy` refinement operation, checks fitting
teacher freeze/RNG and same-state mock route parity, and observes different
aligned vs shifted priorities. These are properties of the 2×2 CPU fixture, not
evidence of held-out effects.

A separate failure test confirms that replacing a map with an equal clone,
mutating it in place, changing the step, or starting a new render before the
prior map is consumed is rejected. A third test sets a **test-only** resource
threshold of 3 Gaussians and shows the composed half-shift path emits a resource
abort before the first oversized growth operation. The actual candidate limit
remains 5,000,000; a resource abort is not an algorithmic count cap or a
scientific negative. Tests retain callback/model state only until an error and
discard the trainer after errors.

The feature strategy and gsplat CPU topology/callback code were real and source
pinned. The renderer, teacher and training data were fake; the teacher was a
small frozen linear module, not VGGT; the fixtures used placeholder geometry and
strategy guards, a small fixed tensor, and no real mask or optimizer restore.
The previous separate half-shift tests exercise mask/current-error logic but do
not supply real camera geometry. No CUDA absolute-gradient aggregation, actual
teacher/data identity, restored optimizer/RNG/camera state, crop/padding, 5M
case, map projection onto genuine render geometry, runtime or memory overhead
is established. Callback ordering on the actual full trainer and all-gates
source/inputs must still pass. `SHA256SUMS` pins the new test; the test contains
hashes of the imported candidate scripts. No existing artifact was changed.
