# Historical map threshold with revised CS

Created 7 November 2026 at user direction. This candidate restores the exact
unmodified historical feature_steered_strategy.py source from the workspace:
threshold = base / (1 + lambda * clamp(saliency_sum / count, 0, 1)), or base
for count zero. With lambda=0.25 this is tau/(1 + 0.25 * mean priority).
The attention_priority.py file is byte-identical to the prior candidate; the
map construction is unchanged. Revised absgrad-ratio CS files are copied from
controls_v1. The previous centered version remains unchanged and locked since
a pending GPU diagnostic has pinned it; that diagnostic is map off and never
uses this map strategy. No map-on training has been executed or validated.
The historical condition includes its global threshold shift; do not claim
that map-on isolates spatial targeting without an additional control.
