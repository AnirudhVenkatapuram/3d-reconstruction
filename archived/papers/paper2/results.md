# Recorded validation results

Draft supplement. Lower DreamSim/LPIPS and higher PSNR/SSIM are better. Reporting tests have not selected these settings. Dense evaluation overlaps training by design; held-out evaluation is excluded from student and teacher. Tables retain failed gates and pending cases.

## Locked magnitude-rank replication

| Capture and initial seed | Protocol | Native DreamSim | Rank DreamSim | Change | Gate |
|---|---|---:|---:|---:|---|
| t02 seed42 | reconstruction | 0.05057447 | 0.05014597 | -0.847% | pass |
| t02 seed42 | heldout | 0.29797794 | 0.29811876 | +0.047% | fail |
| t04 seed42 | reconstruction | 0.12152096 | 0.12163414 | +0.093% | fail |
| t04 seed42 | heldout | 0.39257670 | 0.39225570 | -0.082% | fail |
| t02 seed43 | reconstruction | 0.21457660 | 0.21572789 | +0.537% | fail |
| t02 seed43 | heldout | 0.31166401 | 0.31145223 | -0.068% | fail |

## Geometric-prior discovery: all weights and masks

| Protocol | Mask | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | All-reference gate |
|---|---|---|---:|---:|---:|---:|---:|---|
| reconstruction | quantile | stock_depth_output | 0.048765 | 23.979897 | 0.730156 | 0.319643 | 902696 | reference |
| reconstruction | quantile | depth_001 | 0.045039 | 24.322787 | 0.745868 | 0.295236 | 842687 | fail |
| reconstruction | quantile | depth_01 | 0.159298 | 22.654073 | 0.694544 | 0.379797 | 857248 | fail |
| reconstruction | floor_filtered | stock_depth_output | 0.048765 | 23.979897 | 0.730156 | 0.319643 | 902696 | reference |
| reconstruction | floor_filtered | depth_001 | 0.160882 | 22.472550 | 0.689702 | 0.392632 | 839294 | fail |
| reconstruction | floor_filtered | depth_01 | 0.165836 | 22.602032 | 0.694130 | 0.380868 | 832874 | fail |
| heldout | quantile | stock_depth_output | 0.331688 | 14.397097 | 0.361217 | 0.550369 | 1164692 | reference |
| heldout | quantile | depth_001 | 0.275323 | 15.145114 | 0.367714 | 0.538491 | 1255604 | fail |
| heldout | quantile | depth_01 | 0.308484 | 15.264525 | 0.364089 | 0.534756 | 1164567 | fail |
| heldout | floor_filtered | stock_depth_output | 0.331688 | 14.397097 | 0.361217 | 0.550369 | 1164692 | reference |
| heldout | floor_filtered | depth_001 | 0.297069 | 14.914168 | 0.364746 | 0.535751 | 1233221 | fail |
| heldout | floor_filtered | depth_01 | 0.272320 | 15.517335 | 0.371667 | 0.524052 | 1239009 | fail |

## Frozen geometric-prior diagnostic replication

Weight0.001, quantile mask, same schedule in all cases. Per-view failure in discovery was preserved; these replications are diagnostic.

| Capture | Initial seed | Protocol | Original native30k | Stronger native33k | Native depth-output control | Geometric prior | All-reference per-view gates |
|---|---:|---|---:|---:|---:|---:|---|
| t02 | 42 | reconstruction | 0.05149367 | 0.05057447 | 0.04876513 | 0.04503924 | fail |
| t02 | 42 | heldout | 0.30013642 | 0.29797794 | 0.33168845 | 0.27532324 | fail |
| t04 | 42 | reconstruction | 0.12756031 | 0.12152096 | 0.10227954 | 0.10482287 | fail |
| t04 | 42 | heldout | 0.39531207 | 0.39257670 | 0.42439071 | 0.39058144 | fail |
| t02 | 43 | reconstruction | 0.21620946 | 0.21457660 | 0.04852533 | 0.07748729 | fail |
| t02 | 43 | heldout | 0.31215818 | 0.31166401 | 0.26772183 | 0.28189083 | fail |

## Gradient-routing screen

Quantile targets and weight0.001 fixed. Separate-all controls branch/density-statistic effects; shape-frozen versus separate-all isolates shape gradients.

| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | Gate against native and routing controls |
|---|---|---:|---:|---:|---:|---:|---|
| reconstruction | stock_depth_output | 0.048765 | 23.979897 | 0.730156 | 0.319643 | 902696 | reference |
| reconstruction | depth_001 | 0.045039 | 24.322787 | 0.745868 | 0.295236 | 842687 | fail |
| reconstruction | separate_all_001 | 0.057954 | 23.768407 | 0.724642 | 0.331002 | 864451 | fail |
| reconstruction | shape_frozen_001 | 0.040254 | 24.292729 | 0.747622 | 0.283472 | 909183 | fail |
| heldout | stock_depth_output | 0.331688 | 14.397097 | 0.361217 | 0.550369 | 1164692 | reference |
| heldout | depth_001 | 0.275323 | 15.145114 | 0.367714 | 0.538491 | 1255604 | fail |
| heldout | separate_all_001 | 0.270353 | 15.382500 | 0.365084 | 0.536449 | 1310363 | fail |
| heldout | shape_frozen_001 | 0.353818 | 14.760114 | 0.362379 | 0.564528 | 1213210 | fail |

## Frozen routing contrast replication

| Capture | Initial seed | Protocol | Native depth output | Coupled | Separate all | Shape frozen | Shape vs separate all |
|---|---:|---|---:|---:|---:|---:|---:|
| t02 | 42 | reconstruction | 0.04876513 | 0.04503924 | 0.05795357 | 0.04025352 | -30.54% |
| t02 | 42 | heldout | 0.33168845 | 0.27532324 | 0.27035252 | 0.35381839 | +30.87% |
| t04 | 42 | reconstruction | 0.10227954 | 0.10482287 | 0.12007596 | 0.12753344 | +6.21% |
| t04 | 42 | heldout | 0.42439071 | 0.39058144 | 0.39465847 | 0.41342987 | +4.76% |
| t02 | 43 | reconstruction | 0.04852533 | 0.07748729 | 0.15162475 | 0.14509457 | -4.31% |
| t02 | 43 | heldout | 0.26772183 | 0.28189083 | 0.36177034 | 0.33206886 | -8.21% |

## Initialization controls

All arms start with50,000 primitives and retain native RGB photometry/density control. Geometry and optional RGB are used only at initialization, not as added losses. These are conventional baseline controls.

| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians | All-reference per-view gate |
|---|---|---:|---:|---:|---:|---:|---|
| reconstruction | native_rgb | 0.177283 | 22.541973 | 0.692004 | 0.387124 | 848371 | reference |
| reconstruction | prior_geometry | 0.310934 | 20.370940 | 0.636494 | 0.489776 | 737512 | fail |
| reconstruction | prior_geometry_rgb | 0.288940 | 20.832824 | 0.640116 | 0.488315 | 710009 | fail |
| heldout | native_rgb | 0.293936 | 15.234868 | 0.365415 | 0.530013 | 1237673 | reference |
| heldout | prior_geometry | 0.259519 | 14.069341 | 0.355352 | 0.558166 | 1183785 | fail |
| heldout | prior_geometry_rgb | 0.255996 | 14.080149 | 0.362655 | 0.549244 | 1212116 | fail |

## Observed-ray empty-space training control

All arms compute the same training-ray density graph with native RGB rendering. Weights are zero, 0.0001 and 0.001. These runs share initial tensors but do not share a saved post-warmup state; pre-guidance divergence prevents a clean causal interpretation. Reconstruction arms ran on A6000 and held-out arms on A40.

| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians | All-reference gate |
|---|---|---:|---:|---:|---:|---:|---|
| reconstruction | disabled | 0.147163 | 22.761272 | 0.695285 | 0.387469 | 858495 | reference |
| reconstruction | free_0001 | 0.197022 | 22.029025 | 0.684599 | 0.403727 | 803517 | fail |
| reconstruction | free_001 | 0.091712 | 23.159436 | 0.698801 | 0.382464 | 820322 | fail |
| heldout | disabled | 0.282016 | 14.985774 | 0.366666 | 0.536599 | 1234566 | reference |
| heldout | free_0001 | 0.306708 | 14.784789 | 0.354442 | 0.547213 | 1133038 | fail |
| heldout | free_001 | 0.301566 | 15.112730 | 0.365866 | 0.544153 | 1113469 | fail |

## Frozen camera-clearance diagnostic

Opacity masking uses training-derived camera radii without optimizer updates. Baseline pixels, DreamSim parameter hashes and restored Gaussian tensors are checked. This is a diagnostic, not a geometry-accuracy or compression result.

| Field | Variant | DreamSim | PSNR | SSIM | LPIPS | Suppressed | Gate versus unmodified field |
|---|---|---:|---:|---:|---:|---:|---|
| reconstruction_native_rgb | frozen | 0.177283 | 22.541973 | 0.692004 | 0.387124 | 0 | reference |
| reconstruction_native_rgb | empty10 | 0.183643 | 20.415216 | 0.675660 | 0.411297 | 81276 | fail |
| reconstruction_native_rgb | empty25 | 0.153596 | 20.821648 | 0.663503 | 0.365722 | 168268 | fail |
| reconstruction_native_rgb | guard10 | 0.183643 | 20.415216 | 0.675660 | 0.411297 | 81275 | fail |
| reconstruction_native_rgb | guard25 | 0.153596 | 20.821210 | 0.663452 | 0.365797 | 167603 | fail |
| reconstruction_shape_frozen | frozen | 0.040254 | 24.292729 | 0.747622 | 0.283472 | 0 | reference |
| reconstruction_shape_frozen | empty10 | 0.040314 | 24.222439 | 0.746691 | 0.284070 | 73625 | fail |
| reconstruction_shape_frozen | empty25 | 0.043719 | 23.365808 | 0.737540 | 0.292437 | 176611 | fail |
| reconstruction_shape_frozen | guard10 | 0.040314 | 24.222440 | 0.746691 | 0.284070 | 73624 | fail |
| reconstruction_shape_frozen | guard25 | 0.043725 | 23.365908 | 0.737545 | 0.292418 | 176027 | fail |
| heldout_native_rgb | frozen | 0.293936 | 15.234868 | 0.365415 | 0.530013 | 0 | reference |
| heldout_native_rgb | empty10 | 0.295811 | 15.260997 | 0.364712 | 0.529540 | 129058 | fail |
| heldout_native_rgb | empty25 | 0.290971 | 15.405033 | 0.362945 | 0.525318 | 309038 | pass |
| heldout_native_rgb | guard10 | 0.295811 | 15.260997 | 0.364712 | 0.529540 | 129056 | fail |
| heldout_native_rgb | guard25 | 0.290939 | 15.404897 | 0.362885 | 0.525385 | 308085 | pass |
| heldout_shape_frozen | frozen | 0.353818 | 14.760114 | 0.362379 | 0.564528 | 0 | reference |
| heldout_shape_frozen | empty10 | 0.343476 | 14.817464 | 0.359665 | 0.561048 | 153736 | pass |
| heldout_shape_frozen | empty25 | 0.349352 | 15.035188 | 0.349135 | 0.555885 | 352727 | pass |
| heldout_shape_frozen | guard10 | 0.343476 | 14.817464 | 0.359665 | 0.561048 | 153658 | pass |
| heldout_shape_frozen | guard25 | 0.348988 | 15.034213 | 0.349013 | 0.556006 | 350742 | pass |

## Locked held-out camera-clearance confirmation

The unguarded quarter-radius opacity mask is frozen across all four additional fields. No optimizer updates or per-image threshold selection. Original baseline predictions and metric parameters match.

| Field | Variant | DreamSim | PSNR | SSIM | LPIPS | Suppressed | Original per-view gate |
|---|---|---:|---:|---:|---:|---:|---|
| t04_seed42_stock_depth_output | frozen | 0.424391 | 13.813251 | 0.443593 | 0.652091 | 0 | reference |
| t04_seed42_stock_depth_output | empty25 | 0.414429 | 13.798659 | 0.438177 | 0.644862 | 22021 | fail |
| t04_seed42_depth_001 | frozen | 0.390581 | 13.836843 | 0.437475 | 0.640287 | 0 | reference |
| t04_seed42_depth_001 | empty25 | 0.388935 | 13.932786 | 0.432142 | 0.631532 | 22797 | fail |
| t02_seed43_stock_depth_output | frozen | 0.267722 | 15.355645 | 0.367387 | 0.533062 | 0 | reference |
| t02_seed43_stock_depth_output | empty25 | 0.275591 | 15.419926 | 0.366985 | 0.529910 | 302335 | fail |
| t02_seed43_depth_001 | frozen | 0.281891 | 14.951276 | 0.362196 | 0.541904 | 0 | reference |
| t02_seed43_depth_001 | empty25 | 0.283997 | 15.012556 | 0.360915 | 0.542087 | 307900 | fail |

## Shared-state empty-space validation study

Preregistered same-A6000 forks restore the complete native step1000 state before updates1001–29999. All four arms and both true initial seeds are retained in each protocol. Two disabled forks measure residual CUDA trajectory differences. Missing/failed rows remain explicit; complete rows report saved validation metrics.

| Case | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | Gates versus both disabled forks |
|---|---|---:|---:|---:|---:|---:|---|
| t02_s42_reconstruction | disabled | 0.166479 | 22.572094 | 0.694391 | 0.388174 | 867973 | reference |
| t02_s42_reconstruction | disabled_repeat | 0.171605 | 22.667781 | 0.694774 | 0.385573 | 886897 | reference |
| t02_s42_reconstruction | free_0001 | 0.173601 | 22.764447 | 0.697483 | 0.383778 | 835789 | fail |
| t02_s42_reconstruction | free_001 | 0.165423 | 22.511570 | 0.693067 | 0.385850 | 822957 | fail |
| t02_s42_heldout | disabled | 0.270740 | 15.311411 | 0.368097 | 0.528630 | 1208133 | reference |
| t02_s42_heldout | disabled_repeat | 0.290556 | 15.333372 | 0.367038 | 0.530375 | 1223085 | reference |
| t02_s42_heldout | free_0001 | 0.273416 | 15.078066 | 0.367495 | 0.531135 | 1148734 | fail |
| t02_s42_heldout | free_001 | 0.290435 | 15.189652 | 0.359804 | 0.538185 | 1119167 | fail |
| t02_s43_reconstruction | disabled | 0.046340 | 24.117460 | 0.738299 | 0.304110 | 873403 | reference |
| t02_s43_reconstruction | disabled_repeat | 0.047449 | 24.283208 | 0.731994 | 0.315438 | 879539 | reference |
| t02_s43_reconstruction | free_0001 | 0.051159 | 24.232353 | 0.729731 | 0.320485 | 837142 | fail |
| t02_s43_reconstruction | free_001 | 0.044738 | 24.294194 | 0.737832 | 0.303603 | 851038 | fail |
| t02_s43_heldout | disabled | 0.273308 | 15.121416 | 0.362027 | 0.538829 | 1342353 | reference |
| t02_s43_heldout | disabled_repeat | 0.307862 | 15.011783 | 0.358990 | 0.539869 | 1290905 | reference |
| t02_s43_heldout | free_0001 | 0.268622 | 15.245029 | 0.361096 | 0.529937 | 1258057 | fail |
| t02_s43_heldout | free_001 | 0.271873 | 15.359694 | 0.362053 | 0.526505 | 1240483 | fail |

## Canonical original-component full-training discovery

Native, disabled FSGR, saliency-L1-only and saliency-ADC-only completed30k training on t02 seed42 under both protocols. These are separate full-from-scratch trajectories on A6000, not shared-prefix forks. Large native/disabled dense variation prevents single-run causal attribution. Feature-only/Full30k remain incomplete; their601-step canaries are not endpoint-quality results.

| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians |
|---|---|---:|---:|---:|---:|---:|
| reconstruction | native | 0.062392 | 23.728138 | 0.723370 | 0.340285 | 842283 |
| heldout | native | 0.293438 | 15.121523 | 0.364789 | 0.538965 | 1271996 |
| reconstruction | disabled | 0.174725 | 22.527628 | 0.696938 | 0.384159 | 875048 |
| heldout | disabled | 0.284567 | 15.247278 | 0.363748 | 0.534687 | 1310666 |
| reconstruction | sal_l1 | 0.167266 | 22.760548 | 0.696739 | 0.386835 | 851620 |
| heldout | sal_l1 | 0.313774 | 15.038176 | 0.368707 | 0.548115 | 1187025 |
| reconstruction | sal_adc | 0.304109 | 21.209327 | 0.699682 | 0.425892 | 1449736 |
| heldout | sal_adc | 0.386114 | 13.929242 | 0.354017 | 0.576525 | 2230859 |

No pooled significance claim is made across correlated views or captures of the same campus. Mean improvement does not erase failed per-view checks. Gaussian counts vary; update-matched results do not establish time efficiency. Historical GPU assignments differ between several old and fresh controls; those differences cannot isolate training variability or render-channel effects.
