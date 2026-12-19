# Failure taxonomy

Qualitative analysis tags failure modes so practitioners can interpret metrics that hide local catastrophes. Primary contribution for the paper's qualitative section.

**Summary:** On this outdoor facade, **the same hard stems fail across pose sources**, but **NeRF and 3DGS fail with different looks** — NeRF goes mushy (`blur` / `dynamic_ghost`); splatters go sharp and wrong (`floaters`). Under **nested 100%**, residual ghosts and illegible text survive even when aggregate PSNR looks strong. Under **topology interleaved** holdout, stems `010`/`070` are a 5-way catastrophe and **FSGR / VGGT splat collapse hardest**. Pose source mainly **modulates severity**, not the tag vocabulary. Representative stems: `nested_100` / `image_000095` and `topology_interleaved` / `image_000010`.

## Why taxonomy matters

Aggregate PSNR on 10 test views can mask **catastrophic local failures** — floaters in empty space, erased pedestrians, illegible signage. We tag GT|prediction composites with operational definitions so failures are **discriminable in text**.

- Sample tagged rows: [`results/failure_taxonomy_sample.tsv`](../results/failure_taxonomy_sample.tsv) (includes a `protocol` column; VGGT and COLMAP NeRF rows included)
- GT|pred panels are **not shipped** (they include WRIVA ground truth). Regenerate outside the repo with [`wriva_work/scripts/curate_failure_taxonomy_panels.py`](../wriva_work/scripts/curate_failure_taxonomy_panels.py); see [`assets/figures/failure_taxonomy/README.md`](../assets/figures/failure_taxonomy/README.md).

## Qualitative findings

### Same stem, different failure style (WRIVA NeRF vs splat)

On **`image_000095`** / **`image_000096`** (nested contiguous) and **`image_000010`** / **`image_000070`** (topology interleaved), NeRF and splat share hard views but not appearance:

| | NeRF | 3DGS / FSGR |
|--|------|-------------|
| People | Translucent multi-silhouette smear | Absent, streaked, or texture-replaced |
| Lot / facade | Watercolor blur; illegible APL text | Shard/needle floaters; crystalline asphalt |
| Glass | Over-smoothed | Jagged / non-physical reflections |

Canonical pairs: `nerfacto_image_000095_gt_pred.png` vs `splatfacto_image_000095_gt_pred.png` under both budgets.

### Pose compounding (COLMAP / VGGT vs WRIVA)

Swapping the pose source **does not invent a new failure look**. COLMAP and VGGT NeRF rows still read as `blur` + `dynamic_ghost`; COLMAP/VGGT splat rows still read as `floaters`. What changes is severity and debris density — e.g. VGGT splat on interleaved `010` (~9.9 dB) is worse than WRIVA splat on the same stem; COLMAP splat buries the expectant-mothers sign under green/brown floaters (`pose_vs_wriva` tags in the TSV).

### Nested residual vs topology holdout

- **Nested 100% / 90% / 75%:** failures are **residual fidelity** on the **same** locked test stems (`095` is in the multi-pipeline worst-5 set). Compare budgets only within this nest.
- **Topology interleaved:** failures are **missing-frame extrapolation**. Hard stems jump to `010`/`070`. Label figures `topology_interleaved` — not “90% capture.”

### Panel checklist

| Protocol | Primary stem | Style-contrast extra |
|----------|--------------|----------------------|
| `nested_100` / `nested_90` / `nested_75` | `image_000095` (same stem across budgets) | NeRF vs splat on `096` (also `093`, `099`); mild success e.g. severity-1 stem |
| `topology_interleaved` | `image_000010` and `image_000070` | NeRF vs splat on `080` / `090` |

Filenames: `{method}_image_{stem}_gt_pred.png` with `method` ∈ `nerfacto`, `splatfacto`, `colmap_nerf`, `colmap_splat`, `vggt_nerf`, `vggt_splat`, `fsgr`.

## Protocol column

| `protocol` | Meaning |
|------------|---------|
| `nested_100` | Nested 100% train (locked val/test) |
| `nested_90` | Nested 90% train subset (same val/test) |
| `nested_75` | Nested 75% train subset (same val/test) |
| `topology_interleaved` | Interleaved holdout topology ablation |
| `100pct` / `interleaved` | Legacy aliases in older TSV rows |

Tag vocabulary below is reusable across protocols; failure *emphasis* differs (residual fidelity vs holdout extrapolation).

## Primary tags

| Tag | Definition | Typical pipeline |
|-----|------------|------------------|
| **`floaters`** | Discrete off-surface Gaussians: shards, needles, speckles in empty space | Splatfacto |
| **`opacity_artifacts`** | Continuous wrong opacity: fog, blobs, smoke without distinct shard geometry | Splatfacto, sometimes NeRF |
| **`blur`** | Global high-frequency loss: soft edges, illegible text, watercolor effect | NeRF often; splat sometimes |
| **`dynamic_ghost`** | Moving people/objects: smear, erase, duplicate | Both |
| **`specular_glass`** | Wrong reflections / glass / specular regions | Both |
| **`foreground_hard`** | Ground, facades, repetitive texture failure | Both |
| **`sky_ground`** | Artifacts concentrated in sky or horizon | Both |
| **`edge_depth`** | Vignetting, radial edge collapse, chromatic fringing | Both |

**Practical rule:** Use either `floaters` or `opacity_artifacts` as primary when one dominates. When both co-occur equally in 3DGS, note that splatting couples geometry and transmittance errors.

## NeRF vs splat failure style (same stem, different look)

| Symptom | NeRF (row 1) | Splat (row 2) |
|---------|--------------|---------------|
| Facade detail | Low-frequency blur, mushy texture | Shard-like Gaussians, high-contrast speckles |
| Parking lot | Smooth color drift | Elongated streak primitives on asphalt |
| People / rigs | Smear into ground plane | Absent or replaced by texture field |
| Glass / specular | Over-smoothed reflections | Non-physical wavy patterns |

## Hard views by budget

### 100% — `100pct` (reconstruction fidelity)

Failures under the full training pool: residual `blur`, `floaters`, `dynamic_ghost` on hard stems. Curated panels cover **all seven method rows** on `095` (plus `093`/`096`/`099`).

| Stem | Notes |
|------|-------|
| **`image_000095`** | **5-way** worst-5 intersection (NeRF, splat, COLMAP NeRF/splat, FSGR); VGGT panels tagged on the same stem |
| **`image_000096`** | NeRF worst PSNR; wide field + dynamics |
| **`image_000093`** | MP2 entrance; photographer `dynamic_ghost` + glazing |
| **`image_000099`** | Splat worst PSNR under 100%; streak floaters |

**Pairwise (worst-5 PSNR):** NeRF ∩ splat = **4 stems** (095, 096, 099, 100).

### 90% — `interleaved` (holdout extrapolation)

Test stems are **held out** (`010, 020, …, 100`). Failures emphasize **missing-frame extrapolation**: worse floaters/blur, pose compounding, missing geometry. Hard stems are **not** the 100% 093/095/096 set. Curated panels cover **all seven methods** on `010` and `070`.

| Stem | Notes |
|------|-------|
| **`image_000010`** | **5-way** intersection; picnic tables + walkway |
| **`image_000070`** | **5-way** intersection; MP2 courtyard / expectant-mothers sign |
| **`image_000080`** | NeRF ∩ splat worst-5 |
| **`image_000090`** | Worst splat PSNR under interleaved |

**Pairwise (worst-5 PSNR):** NeRF ∩ splat = **3 stems** (010, 070, 080).

## Symptom → tag quick reference

- **Shard-like noise, rainbow speckles** → `floaters` — check initialization and scene coverage
- **Large mushy blobs, parking lot haze** → `opacity_artifacts`, `blur` — check COLMAP quality
- **People smeared or erased** → `dynamic_ghost` — static-scene methods; expect failure under casual capture
- **Glass warped or duplicated** → `specular_glass` — report qualitative panels, not PSNR alone
- **Uniform softness, illegible text** → `blur`, `foreground_hard` — common NeRF failure mode
- **Vignetting, rainbow edges** → `edge_depth` — check calibration and eval consistency

## When metrics disagree with your eyes

1. Sort by **LPIPS** (higher = often worse perceptually), not only PSNR
2. Read **worst-k lists** in metrics JSON — means hide outliers
3. Inspect the **same stem** across pipelines when poses align
4. Match the **protocol** — 100% residual failures ≠ 90% holdout stems
