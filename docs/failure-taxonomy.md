# Failure taxonomy

Qualitative analysis tags failure modes so practitioners can interpret metrics that hide local catastrophes. Primary contribution for the paper's qualitative section.

## Why taxonomy matters

Aggregate PSNR on 10 test views can mask **catastrophic local failures** — floaters in empty space, erased pedestrians, illegible signage. We tag GT|prediction composites with operational definitions so failures are **discriminable in text**.

Sample tagged rows: [`results/failure_taxonomy_sample.tsv`](../results/failure_taxonomy_sample.tsv)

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

## Shared hard views

Worst-5 PSNR overlap across all four WRIVA-pose runs (NeRF + splat, 100% + 75%):

| Stem | Notes |
|------|-------|
| **`image_000093`** | 4-way intersection; asphalt + glazing failures |
| **`image_000095`** | Extreme difficulty; best opening example for "metrics hide local failure" |
| **`image_000096`** | 4-way intersection; wide field + dynamic content |

**4-way intersection:** `image_000093`, `image_000095`, `image_000096`

### Pairwise overlap (worst-5 PSNR)

- NeRF 100% ∩ Splat 100%: **4 stems** (093, 095, 096, 100)
- NeRF 100% ∩ NeRF 75%: **4 stems** (093, 095, 096, 099)
- Splat 100% ∩ Splat 75%: **4 stems** (093, 094, 095, 096)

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
4. For capture stress, use **paired stems** on locked packs (all 10 test views shared)
