# B4/B5 provisional child specifications — 7 November 2026

Owner `/root/data_teacher`. Status: **DRAFT_NOT_FROZEN_NOT_RELEASED**. The
drafts copy planned tasks and evidence only. No external-scene quality data,
images, fitting, GPU, jobs or scientific outcomes were examined.

`B4_CHILD_SPEC_DRAFT.json` contains 132 rows: six fixed scene identities ×
two seeds × five controlled arms × map-off/aligned, plus native map-off for
each scene/seed. Fixed identities and provisional view-split lists are referenced
by digest from the master's existing split identity receipt; this is not an
input/loader/exposure lock. Actual B4 still requires the B3 scientific gate,
claim/direction freeze, external-scene CPU gate, B4 GPU correctness and written
release. No scene, seed or subgroup can be chosen after seeing outcomes.

`B5_CHILD_SPEC_DRAFT.json` contains 80 rows in two separate 40-fit panels, each
bicycle/train × two seeds × map-off/aligned × five controlled arms. Panel A
changes the implementation to the candidate standalone trainer and retains the
VGGT objective. Panel B retains the reference Splatfacto implementation and
changes the objective to LPIPS-Alex. The standalone candidate has independent
density code but shares a gsplat renderer family; it is not renderer-independent
and has not been adapted or correctness-tested for this study. Both panels use
the same fixed map policies, subject to their respective source/data audits.

The LPIPS coefficient is **not measured**. The prescribed candidate is a
training-only ratio of median beta×VGGT RGB-gradient norms to median unweighted
LPIPS RGB-gradient norms, over 16 fixed training views from seed-42 step-1000
prefixes across t02/t04. The coefficient must be measured and frozen before
B2 scientific outcomes under the authorized preparation allowance; invalid,
zero or nonfinite gradients fail. There is no quality tuning or sweep. In B5
panel B, LPIPS is a training-aligned secondary metric and DreamSim remains the
primary endpoint.

The B4 family consists of D, E_off, E_aligned, R_aligned and K_aligned. The
default prespecified analysis uses simultaneous 95% family coverage via five
Bonferroni 99% paired scene-level t intervals with five degrees of freedom;
the actual claim direction and type must be fixed after B3 and before fresh
confirmation. Benefit/harm reversal requires separately supported opposite
signs and the prescribed margins. Six scenes do not guarantee precision.
B5's two reused scenes support descriptive per-scene/seed transfer, not a new
broad scene-population significance claim. Retain every conflicting metric,
resource failure, count and uncertainty.

B4's ceiling is 138 GPU-hours (6 prep/correctness plus 132 fits/scoring), B5's
84 (4 plus 80), with 1 hour per fit including scoring and at most two project
GPUs across all work. Prior feature fits took approximately 12 allocated GPU
hours on older paths; neither B4 nor B5 cost is currently measured. Camera/
image and target-assisted SfM exposure, train/truck resize provenance, actual
train-only teacher contexts, masks, restore and real callbacks remain open.
An infeasible phase is a gap rather than permission for outcome-guided edits.

`python -m unittest -v test_drafts` passed five structural fixture tests. Current
drafts each pass structural/evidence-digest checks. Release-check correctly
reports 397 B4 issues (396 null per-row source/input/child hashes plus no master
decision) and 241 B5 issues (240 null hashes plus no decision). The checker
checks geometry of a proposed matrix and hashes; it cannot authenticate evidence,
decide scientific gates or grant submission authority. Do not use any row as a
release receipt. If the master prospectively changes an unopened matrix, create
a new version before outcomes rather than tuning or silently rewriting it.
