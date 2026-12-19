# Paper 1 protocol and evidence audit

Checked against scratch artifacts and checked-in CSVs on **19 October 2026**. No experiments were modified or launched.

## Original split issue: resolved

The existing nested `t02` packs satisfy the requested design:

| Budget | Master training frames | COLMAP-exported training frames | Validation | Test |
|---|---:|---:|---:|---:|
| 100% | 85 | 84 | 5 | 10 |
| 90% | 77 | 75 | 5 | 10 |
| 75% | 64 | 63 | 5 | 10 |

- Training sets are strictly nested; renderer training has no validation/test overlap.
- Validation and test transforms are byte-identical across budgets.
- All 18 core result files score precisely `image_000091`–`image_000100`.
- The means and population standard deviations of PSNR, SSIM, LPIPS and DreamSim in all **54** CSV rows reproduce from their raw per-image values (tolerance 0.000002).
- All core DreamSim outputs identify `open_clip_vitb32`.
- The intended submission scripts separate interleaved topology from nested budgets and exclude FSGR by default.

The training-pool percentages use ceiling rounding. Subsets are lexicographic prefixes, so “reduced capture” also shortens trajectory support. This is valid when described as prefix truncation, but does not isolate frame density at fixed spatial support.

## Controls still needed for the intended factorial claim

These are observed configuration differences, not hypothetical concerns:

| Issue | Evidence | Consequence/action |
|---|---|---|
| Camera refinement differs by renderer | All core Nerfacto configs use `SO3xR3`; all core Splatfacto configs use `off`. | Report the existing result as a pipeline comparison. Use fixed calibration for both in the primary controlled track; place refinement in a separate ablation. |
| Collider differs within Nerfacto | WRIVA runs set `enable_collider=false`; COLMAP/VGGT set `true`. | Harmonize within Nerfacto across pose sources. |
| Splat optimization differs by pose source | WRIVA alpha cull/densify thresholds are 0.005/0.0004; COLMAP/VGGT are 0.1/0.0008. | Harmonize Splatfacto settings across calibration sources before attributing differences to calibration. |
| Reference pixel grids differ | Existing composites have reference halves at 1008×756 or 1007×755. | Audit distortion, cropping and resizing consistently. Matching target stems does not guarantee a matched image grid. See `pixel_grid_audit.json`. |
| COLMAP loses training images | Exported lists contain 84/75/63 training frames. | Report nominal and realized coverage. Add a common-training-support comparison if isolating calibration among successful registrations. |
| Targets participate in calibration | VGGT bundle totals 100/92/79, including all 15 validation/test images; COLMAP logs record target registration and final BA. | Explicitly label renderer holdout with target-assisted calibration. A strict training-only track requires frozen training geometry and target localization. |
| Initialization is not established by config | `load_3D_points=true` and `random_init=false`, but exported transforms have no `ply_file_path`; default loader point-cloud paths are absent in the inspected 100% packs. | Do not claim the splat models used COLMAP/VGGT sparse-point initialization without runtime provenance. Nerfstudio can fall back to random points. |
| Single seed | All 18 core saved configs use seed 42, checkpoint 29,999 of 30,000 iterations. | Across-view std is not seed variability. Replicate seeds and independent captures before inferential interaction claims. |
| Incomplete metric pin | Raw DreamSim results record version `unknown`, despite the documented 0.2.1 pin. | Preserve the observed type; record package/version and model-weight hashes for final scoring. |

Camera sources also export different intrinsics/camera models. The study should consistently say calibration **pipeline**, unless an extrinsics-only intervention is actually performed. Actual effect sizes from the unmatched pilots are not estimates of isolated pose or representation effects.

## Supplementary protocols

`t02 train_incl` training counts are **100/92/79**, including the ten scored test views and five validation views. `t04 train_incl` counts are **300/275/237**, also including its scored views. Its underlying non-evaluation pool is 255/230/192. Existing documentation's `t04` 300/275/237 counts describe reconstruction totals, not disjoint novel-view training sizes.

`t04` COLMAP outputs score **11/30** designated test views at every budget; WRIVA/VGGT score **30/30**. Even identical 11-view COLMAP support across budgets does not make a comparison against the other methods' 30-view aggregate valid. The draft includes those rows only as clearly labeled conditional recreation scores with coverage. No held-out `t04` replication exists in the audited result tables.

The interleaved results use different target stems and remain a separate ablation. Historical `7row_100pct`/`7row_90pct` tables are excluded from the manuscript's primary numerical comparisons. No aggregate subtraction between the two is used.

## Taxonomy provenance

**19 existing TSV entries** labeled `nested_100` have PSNR values that differ from the corrected held-out run on the same named method/stem. For example, WRIVA Nerfacto on `image_000095` is 16.252165 in the TSV and 13.622266 in the corrected core result. The TSV has no checkpoint identity to resolve the discrepancy. Relabeling alone is insufficient evidence that those annotations describe the corrected renders.

The draft therefore uses a new, explicitly exploratory observation manifest for `image_000095`, freshly inspected across all six corrected cells. It retains metric-file and composite hashes, exact checkpoint paths, and visible observations, and identifies the drafting assistant as annotator. It is not a human-rated taxonomy validation or prevalence study. Original annotations are preserved.

## Practical order for the next experimental pass

1. Freeze common preprocessing/reference pixels and common settings within each renderer; record effective initialization and camera-normalization conventions.
2. Run the corrected 3×2 core on the existing fixed `t02` targets, controlling camera refinement explicitly. Preserve old runs as pilots.
3. Add repeated seeds and independent held-out captures, including `t04`; predefine how missing calibration/render targets affect reporting.
4. Reannotate a prespecified collection of corrected panels, including successes; obtain independent human raters and agreement/severity records.
5. Add spatially balanced nested sampling and the topology comparison as separately labeled ablations. Keep target-assisted versus strict training-only calibration tracks explicit.

The draft and literature review can be developed now. Stronger controlled or generalizable claims depend on those new measurements; no expensive reruns have been silently started.

## Reproduction

From the repository root:

```bash
python papers/paper1/audit_evidence.py
python wriva_work/scripts/assert_nested_budget_packs.py \
  --pack100 /scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100 \
  --pack90 /scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_90 \
  --pack75 /scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_75
```

The stored `evidence_audit.json` records pack/source/config SHA-256 values and paired per-view contrasts. It is a dated snapshot of accessible artifacts, not proof that historical training used today's source-code checkout or that every preprocessing/runtime decision has been reconstructed.
