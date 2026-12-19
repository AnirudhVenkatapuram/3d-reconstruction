# U1 work order: audit before experimental release

Status: READY for the next execution session. Owner: master unless assigned to
another session. Read root AGENTS.md, GOALS.md and PLAN.md, then the literature
review. This work order does not submit or release GPU jobs.

Owned outputs: this u1/ directory and local_artifacts/session_handoffs/U1-audit.md.
Do not change the closed R0–R5 evidence or shared implementation in place.
Use a separate versioned source directory for later controls. The master owns
root board edits, phase decisions and manuscript framing.

Ordered tasks:

1. Verify pinned old evidence and current scheduler/receipts; avoid duplicate work.
2. Read closest primary papers and official code, pin versions, and write
   NOVELTY_MATRIX.md. Distinguish reported absence of a control from verified
   code absence. A question already answered is a legitimate no-go.
3. Audit FSGR genuine attention extraction, map/error weighting, feature graphs,
   ADC statistics, existing quota/replay semantics and wrapper/native differences.
   Specify F/R same-state gradient parity and S computation control.
4. Inventory the six prospective independent scenes and strong initialization;
   write DATA_MANIFEST.json with camera/RGB exposures, splits and availability.
   Choose/freeze a second independent density implementation by semantics and
   feasibility, not by favorable scores. No test-output inspection for tuning.
5. Write CLAIMS.md, U2_SPEC.json and U3_SPEC.json, loss/map equations, fixed beta/
   lambda definitions, crop/resize/shift tests, event eligibility and exact count/
   RNG/lineage rules. Resolve QA/QT exogenous-quota feasibility before promising
   a matched-population claim. Define statistical estimands/analysis scripts.
6. Create hashed source/input/recipe snapshots and actual row-level manifests,
   CPU/GPU resource requests and correctness-gated Slurm DAG. Planning rows stay
   NOT_RELEASED until all prerequisites are satisfied.

Done: all audit/spec files above, meaningful CPU checks, explicit residual gaps,
and U1_DECISION.md with PASS_TO_U2, NO_NEW_EXPLANATION or a data/infrastructure gap.
No image-quality gate, no new hyperparameter search, no external publication.
The next phase may run correctness probes only after its child spec is frozen;
all scientific fits wait for successful correctness and a written release receipt.
