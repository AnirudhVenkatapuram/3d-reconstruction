# Failure tag definitions (taxonomy)

Use these **operational** definitions so tags are **discriminable** in text. In **3DGS**, “floaters” and “opacity errors” often **co-occur**; when they are indistinguishable in practice, use **`gaussian_spurious_geometry`** as **primary** and reserve **`opacity_artifacts`** for **haze / transmittance** without discrete shards.

---

## Primary tags (refined)

| Tag | Definition | Typical pipeline |
|-----|------------|------------------|
| **`floaters`** | Discrete off-surface Gaussians: shards, needles, speckles, **localized** wrong geometry in mostly empty space. | splatfacto |
| **`opacity_artifacts`** | **Continuous** wrong opacity / transmittance: fog, large blobs, “smoke,” **without** resolving into distinct shard geometry. | splatfacto, sometimes NeRF |
| **`gaussian_spurious_geometry`** *(optional merged use)* | Use when **both** discrete floaters and opacity-like haze are present and **not** separated; state in prose that 3DGS couples these. | splatfacto |
| **`blur`** | Global or broad loss of high frequency: soft edges, illegible text, watercolor effect **without** dominant shard noise. | NeRF often; splat sometimes |
| **`dynamic_ghost`** | Moving people/objects: smear, erase, duplicate. | both |
| **`specular_glass`** | Wrong reflections / glass / specular regions. | both |
| **`foreground_hard`** | Ground, facades, repetitive texture failure (not only sky). | both |
| **`sky_ground`** | Artifacts concentrated in sky or horizon. | both |
| **`edge_depth`** | Vignetting, radial edge collapse, chromatic edge fringing. | both |

---

## Mutual exclusivity (practical rule)

- **Either** label **`floaters`** **or** **`opacity_artifacts`** as **primary** when one mode **dominates** (shards vs haze).
- If both dominate equally: **`gaussian_spurious_geometry`** as primary **or** **`floaters`** primary + **`opacity_artifacts`** secondary **with one sentence** in the paper defining the split.

---

## Secondary tag

Secondary = **complicating factor** (e.g. `dynamic_ghost` with `blur`). Avoid repeating the same concept twice unless **distinct** (e.g. `floaters` + `sky_ground`).
