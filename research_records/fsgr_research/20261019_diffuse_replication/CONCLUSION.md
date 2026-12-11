# Replication conclusion

All16 GPU jobs (one provenance/baseline audit plus15 continuations) and the reporting job completed0:0 under ml_at_uva. All288 recorded integrity checks pass. The t04 camera transform and scale reproduce the saved values exactly; six native/render comparisons differ by at most1.20e-6. No crash or invalid-metric result requires a rerun. The error files contain deprecation and optional TF32 warnings.

Candidate: native DC color3 +opacity1 +axis-scale3, with original Adam history and600 extra updates. Centers, quaternion rotations and angular SH remain fixed. This is a parameter-subset refinement, not a new architecture. Three seeds vary continuation camera order; each scene still uses a single previously trained base. t02 seed42 is reused discovery evidence.

| Scene | Frozen base | Full native59 | Position-fixed56 | Candidate7 | Candidate vs56 |
|---|---:|---:|---:|---:|---:|
| t02 | 0.0777647 | 0.0629785 | 0.0623495 | 0.0621043 | -0.393% |
| t04 | 0.2165709 | 0.2144474 | 0.2127794 | 0.2115880 | -0.560% |

Table entries are mean validation DreamSim across the three update-order seeds; lower is better. Candidate beats full native in all6 paired scene/seed means and the position-fixed reference in5/6. Relative mean gains over the position-fixed reference are0.39% for t02 and0.56% for t04, with8.43x fewer active variables than full native. These are modest gains, with no significance or novelty claim. Candidate reporting-test means are0.0480972 (t02) and0.2083148 (t04), versus0.0485081 and0.2084576 for position-fixed56. Test values did not select the candidate.

Original robustness gate: t04 passes every check, with12/15,14/15 and13/15 validation views improved across seeds42,17,43. t02 fails: seeds17 and43 improve3/5 views, below4/5, and seed43 raises image89 DreamSim from0.0121846 to0.0142537 (~17.0%, absolute+0.0020691), above the fixed5%+.001 tolerance. Full native and position-fixed56 also worsen that view by~28.4% and~29.5%, respectively. Candidate reduces that regression but does not satisfy the preservation criterion. This is evidence of view/order sensitivity in continued optimization, not an execution failure; its mechanism has not been isolated.

The small advantage over the strongest control is also view-sensitive: removing image88 from t02 or image267 from t04 reverses the candidate-versus-control mean difference. Those views remain in the original mean; neither exclusion nor any relaxed threshold is used to claim success.

Decision: the reduced-capacity mean-quality signal replicated, but the combined robust-quality gate failed. Keep the efficient-head architecture claim closed for now. The next useful research question is how to constrain refinement so already-good views stay good; another unconstrained parameter-count reduction does not address the observed failure. Do not claim measured end-to-end speed, compression, semantic-feature preservation or publishable architectural novelty from these runs. No new training jobs were submitted during this outcome review.

See RESULTS.md for every seed, completion_audit.json for the original gates and all integrity checks, and DIAGNOSIS.json for this compact review.
