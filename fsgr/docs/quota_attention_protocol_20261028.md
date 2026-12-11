# Growth-location allocation with native current-state quotas

Declared 28 October 2026 after completing the original held-out three-seed
study and inspecting 17/18 strength/control follow-up results. This is another
validation-selected architecture experiment, not independent confirmation.

Default static attention averages DreamSim 0.286327, compared with native
0.306935 and guidance-disabled FSGR 0.280632. Thus the initial seed-42 improvement
is not a consistent gain over the disabled control. Attention×error averages
0.289431 versus error-only 0.334351 and shifted attention×error 0.294167.
The current threshold rule can only increase growth pressure, so it combines
allocation placement with a general growth change.

## Architecture change

At each refinement, compute the native clone and split masks from the **current
run's own state**. Preserve their two counts and every mandatory screen-size
split. Rank eligible primitives using

`score_i = native_gradient_i * (1 + lambda * (2 * mean_priority_i - 1))`.

Select the same native number of small primitives for cloning and the same
number of nonmandatory large primitives for splitting. Keep native size classes,
mandatory splitting, clone/split order, optimizer-state resizing, opacity rules
and pruning. Preserve even native clone/mandatory-split overlap; do not silently
change that behavior. A uniform per-Gaussian priority and zero strength reproduce
the native masks exactly for a given state, including gradient-threshold ties.

This separates steering from adding extra candidates **within each refinement**.
It does not force final Gaussian populations or compute to equal those of
another independently optimized run. Changed primitives alter later gradients,
pruning and future native quotas. Report final counts and time without claiming
exact cross-run capacity matching.

The uniform control uses priority 0.5 per primitive, including projected centers
outside the image. A constant image map alone is insufficient for exact native
mask identity because the existing sampler assigns zero outside the image.
No claim that attention is semantic importance is introduced.

## Six arms and execution

- Uniform per-Gaussian quota control, strength 0.25.
- Genuine static attention, strength 0.25.
- Spatially shifted static attention, strength 0.25.
- Genuine static attention, strength 0.5.
- Current-error priority, strength 0.25.
- Attention×current-error priority, strength 0.25.

Keep t02's 85 training RGB images, fixed WRIVA cameras and the same existing
teacher maps. Exclude all 15 validation/reporting RGB targets from student and
teacher training. Use seeds 42/43/44, fixed final 30k updates, A6000 GPUs and
ml_at_uva. Feature loss and weighted L1 remain off. Retain the common 5M resource
abort, with no global algorithmic point cap or quality stopping.

Six 5001-update GPU canaries must exercise actual refinement at 600 and continue
past the native screen-size phase ending at 4000. The first refinement is
dominated by mandatory screen-size splits, so a 601-step test alone cannot
adequately exercise the new allocation rule. The prepared v1 stage was not
submitted; v2 strengthens this correctness gate without viewing new quality
results. In addition
to the existing native-RGB, initialization and exposure checks, record every
native/selected clone/split count. Uniform must have zero selection differences.
Only an all-pass gate releases all 18 full fits. All outcomes and per-view scores
are retained; no automatic method promotion or reporting-view scoring occurs.

Only the isolated experiment adapter replaces the growth-selection operation.
The existing core model and old frozen studies remain unchanged. This is a
declared experimental allocation rule, not a reproduction or established optimum.

## Cross-capture transport test

Independently test the original, unchanged attention0.25 and attention×error0.25
settings on t04, together with native, disabled, error-only and shifted-product
controls, before tuning anything on that capture. t04 has 255 training RGB,
15 validation and 30 reporting targets. Teacher contexts use training RGB only.
All six methods use three seeds and final30k updates. This tests transfer across
captures at the same campus; it is not independent-site replication. The quota
architecture will require its own later locked transfer test if it merits one.
