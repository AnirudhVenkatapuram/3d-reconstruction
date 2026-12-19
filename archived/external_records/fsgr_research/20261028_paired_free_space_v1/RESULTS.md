# Shared-state empty-space validation study

All four arms branch after native step1000 with identical audited model, optimizer, scheduler, density-control, camera and RNG state. All hardware is A6000. Two zero-weight forks measure residual trajectory sensitivity; they are not a confidence interval. No reporting-test scores select settings.

| Case | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | Gates vs both zero-weight forks |
|---|---|---:|---:|---:|---:|---:|---|
| t02_s42_reconstruction | disabled | 0.16647943 | 22.5721 | 0.694391 | 0.388174 | 867973 | reference |
| t02_s42_reconstruction | disabled_repeat | 0.17160469 | 22.6678 | 0.694774 | 0.385573 | 886897 | reference |
| t02_s42_reconstruction | free_0001 | 0.17360104 | 22.7644 | 0.697483 | 0.383778 | 835789 | fail |
| t02_s42_reconstruction | free_001 | 0.16542292 | 22.5116 | 0.693067 | 0.385850 | 822957 | fail |
| t02_s42_heldout | disabled | 0.27073973 | 15.3114 | 0.368097 | 0.528630 | 1208133 | reference |
| t02_s42_heldout | disabled_repeat | 0.29055626 | 15.3334 | 0.367038 | 0.530375 | 1223085 | reference |
| t02_s42_heldout | free_0001 | 0.27341563 | 15.0781 | 0.367495 | 0.531135 | 1148734 | fail |
| t02_s42_heldout | free_001 | 0.29043489 | 15.1897 | 0.359804 | 0.538185 | 1119167 | fail |
| t02_s43_reconstruction | disabled | 0.04633982 | 24.1175 | 0.738299 | 0.304110 | 873403 | reference |
| t02_s43_reconstruction | disabled_repeat | 0.04744930 | 24.2832 | 0.731994 | 0.315438 | 879539 | reference |
| t02_s43_reconstruction | free_0001 | 0.05115883 | 24.2324 | 0.729731 | 0.320485 | 837142 | fail |
| t02_s43_reconstruction | free_001 | 0.04473755 | 24.2942 | 0.737832 | 0.303603 | 851038 | fail |
| t02_s43_heldout | disabled | 0.27330817 | 15.1214 | 0.362027 | 0.538829 | 1342353 | reference |
| t02_s43_heldout | disabled_repeat | 0.30786242 | 15.0118 | 0.358990 | 0.539869 | 1290905 | reference |
| t02_s43_heldout | free_0001 | 0.26862175 | 15.2450 | 0.361096 | 0.529937 | 1258057 | fail |
| t02_s43_heldout | free_001 | 0.27187313 | 15.3597 | 0.362053 | 0.526505 | 1240483 | fail |

Status: complete_paired_validation

Keep absolute quality, per-view regressions, both zero-weight controls, and all seeds/protocols. Two initial seeds of one capture do not establish a population effect or independent-site generalization. Any proposed method requires capture confirmation and locked reporting evaluation.
