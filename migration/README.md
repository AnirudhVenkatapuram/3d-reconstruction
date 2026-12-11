# Personal reconstruction archive

Prepared 2026-12-11 from `/home/qzf7nj/nerf` for a new private personal GitHub repository named `3d-reconstruction` (proposed name). No online repository or Drive upload has been created yet.

## Provenance

Existing Git history is retained from https://github.com/ML-UVA/jhapl-nerf. Original authorship and LICENSE remain in place. Current source files are overlaid onto that history. The original repository and its remotes are unchanged. This repository has no remote until the personal destination is confirmed.

- Root folders: current working files from the existing reconstruction repository.
- `workspace/`: research notes and auxiliary source files outside the original Git root. These are preserved copies, not necessarily the canonical implementation.
- `external_records/`: selected campaign-level Markdown, tables, configurations and JSON summaries copied from scratch (up to three directory levels; not a complete scratch archive).
- `research_records/`: eligible text records from the home-directory local artifacts; large files and symlink targets are catalogued separately.
- `/home/qzf7nj/reconstruction-migration/`: preservation bundle, tracked-change patch, copy checksums, and excluded-file/symlink inventory. This directory must also be backed up.

Scientific notes are historical evidence and can conflict. Root `workspace/GOALS.md` and `workspace/PLAN.md` contain the latest observed research direction. Preserve failed and negative experiments. Migration does not establish or strengthen any scientific claim.

## Large-file storage plan

Proposed Google Drive root: `3D-Reconstruction/` with `datasets/`, `experiments/`, `renders/`, `snapshots/`, and `manifests/`. Drive account and free capacity still need verification. No files have been uploaded.

Priority source roots (initial allocated disk sizes, not deduplicated upload sizes):

| Source | Approximate size | Content |
|---|---:|---|
| `/home/qzf7nj/nerf` | 74 GiB | Source, notes, local artifacts |
| `/scratch/qzf7nj/wriva` | 1.1 TiB | Research, datasets/exports, paper outputs |
| `/scratch/qzf7nj/nerf` | 208 MiB | Legacy data and logs |
| `/scratch/qzf7nj/vggt` | 808 KiB | Additional source |

Important scratch subdirectories include `fsgr_research` (472 GiB), `paper1_v2` (155 GiB), `wriva_work_exports` (370 GiB), and `fsgr_home_archive` (25 GiB). These sizes can include overlapping exports. This is an initial inventory, not proof that every reconstruction asset has been found.

Copy actual symlink targets once and record their mapping. Do not blindly dereference all links: some link to another archived experiment. Preserve originals until checksums and a restore check succeed. Snapshot active experiment directories only after recording any concurrent writes.

Next transfer stages: (1) private personal GitHub upload, (2) complete file inventory and checksum manifest for Drive, (3) resumable copy to the verified account, (4) verification and a sample restore, (5) remaining non-reconstruction projects.
