# Severity scale (1–3): calibration and skew

## Definitions (use in paper)

| Level | Meaning |
|-------|--------|
| **1** | **Minor:** Scene structure and semantics clear; defects are **localized** softness or noise; usable for many documentation uses after disclosure. |
| **2** | **Moderate:** Clear degradation—text or fine geometry **often** unreliable; scene **interpretable** but not publication-quality without caveats. |
| **3** | **Severe:** **Major** loss of structure, semantics, or legibility on large image regions; **not** trustworthy for decisions that depend on accurate appearance/geometry. |

**Severity is ordinal and subjective** within these bands; it is **not** a ratio scale.

---

## Why many rows are Severity 3

The template includes **full** test splits for splatfacto (13 + 9 views) and NeRF (7 views) on a **hard** real outdoor scene. **Many** test views show **strong** errors under these **fixed** checkpoints—not a “worst-k only” subset. So a **high fraction of 3s** reflects **distribution of error on this task**, not a miscalibrated rubric **unless** every view were equally bad (they are not: see Severity 1–2 rows).

**For practitioners:** Severity still supports **relative** triage (1 vs 3) and **pairing** with metrics; it does **not** imply “most frames are unusable in all applications” without context.

---

## Optional recalibration

If reviewers require a **more spread** distribution:

1. **Subdivide Severity 3** into **3a** (recoverable with heavy post) vs **3b** (catastrophic), **or**  
2. **Re-rate** borderline **3 → 2** where notes support “interpretable scene layout” (do this **consistently** with written criteria).

Document any change in an appendix **version note** for the TSV.
