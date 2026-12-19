# Prospective discovery completion audit — frozen while array runs

Scope: all 44 prescribed rows, lower-is-better DreamSim, validation data only;
no reporting-test targets, no rerun/selection, no tuning based on outcomes.
This audit does not release B4 or freeze a discovery-selected B4 claim.

A successful task needs terminal Slurm COMPLETED 0:0, the matching row and
step29999 TRAIN_COMPLETE receipt, validated checkpoint and sidecar hashes,
SCORED validation summary, exactly the expected validation identities, finite
PSNR/SSIM/LPIPS/DreamSim and agreement between reported per-view and aggregate
values. Failures, resource aborts, missing metrics, scoring failures and
incomplete rows remain explicit; a saved checkpoint with scoring failure is not
lost but is not a complete scored run. Output every row and task state. No score
is inferred for a failed run, no data replaced, no subgroup or checkpoint picked.

Prespecified discovery contrasts on each capture/seed, all at repeat0:
E_off=Y(C11,off)-Y(C00,off), E_on=Y(C11,on)-Y(C00,on), D=E_on-E_off;
R_m=Y(C11,m)-Y(C10,m); K_m=Y(C11,m)-Y(CS,m), m off/on. Negative E means
benefit; D alone is not sign reversal. Map-on contains both allocation and a
threshold shift. C10 versus C11 is conditional direct-ADC policy contrast,
not a unique mediation fraction. Track N/Z/C00 differences and the extra seed42
repeat pair N and C00 separately; no equivalence claim from nonsignificance.
Report per-view values, PSNR/SSIM/LPIPS, worst-20% DreamSim, primitive counts,
elapsed allocated GPU time and all conflicts. Missing contrasts remain missing.

Two campus captures are a single site, and correlated views/repeats are not
independent scene samples. Discovery uses descriptive pairs; no scene-population
significance or main-conference confirmation claim is inferred. The six-scene
B4 sign, family and relevant thresholds must be frozen before fresh outcome
access. Margins 0.005 mean and 0.010 tail are engineering tolerances, not human
perception thresholds. C01 and shifted maps are absent; no factorial C01 term.
