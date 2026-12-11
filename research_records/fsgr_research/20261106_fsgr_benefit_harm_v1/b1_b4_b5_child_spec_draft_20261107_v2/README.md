# B4/B5 provisional child specifications v2 — 7 November 2026

Owner `/root/data_teacher`. Status: DRAFT_NOT_FROZEN_NOT_RELEASED. This version
corrects an ambiguity in v1 and preserves all v1 files. It submits no jobs,
reports no new scientific data and grants no release.

B4 remains exactly the same 132-row draft and retains the five-contrast,
six-scene simultaneous interval family. B5 remains the same 80-row matrix,
with separate 40-row implementation/VGGT and reference-implementation/LPIPS
panels. For B5, each scene/seed is reported descriptively by direction and
practical magnitude; the two reused scenes do not support a new population
significance claim, and B5 alone does not establish sign reversal.

A recursive JSON comparison against v1 shows no B4 changes. In B5 it found
only `analysis_family.default_intervals`, `analysis_family.caveat` and
`analysis_family.reversal` changed. All scene/split evidence, candidate routes,
budgets, tasks and missing hashes remain the same. The detailed source, data,
calibration, teacher, geometry, transfer and runtime limitations in the v1
README still apply.

Six CPU tests passed, including explicit refusal if the B4 interval is placed
in B5. Draft structural/evidence checks pass. Release checks still reject all
396 B4 and 240 B5 null per-row source/input/spec hashes and the missing master
decisions. The validator only checks structural consistency and cannot release
any phase or substitute for source/data, GPU correctness and scientific gates.
