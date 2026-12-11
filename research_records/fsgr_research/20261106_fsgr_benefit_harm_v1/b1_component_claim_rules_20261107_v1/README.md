# Draft component-level confirmation rules — CPU only

These pure helpers express existing PLAN arithmetic: an effect has directional
support only when its fixed-direction interval excludes zero and its estimate
reaches the predeclared practical margin; reversal additionally needs both
condition effects supported in opposite directions. Bounded equivalence needs
the entire interval strictly inside the engineering bounds. It is not inferred
from an interval crossing zero. Zero-touching bounds do not count as exclusion.

This is **not** a complete B4 decision, an analysis lock, or publication claim.
The primary interaction D and the other frozen mechanism contrasts must also
be evaluated according to the eventual B3-frozen claim. The helpers do not
authenticate input data, validate interval coverage or independence, check
metrics/exposure/cost/negative cases, or calculate intervals. The 0.005 default
is the existing engineering tolerance, not a human perception threshold. No
actual outcomes were used. Parent/master must independently review and decide
whether to integrate and freeze this version.
