# Paper outline (regime-first, 7-row factorial)

Use this as the **section skeleton** for the LaTeX/Markdown draft.

---

1. **Abstract** — Practitioner problem; WRIVA slice; pose × renderer factorial + FSGR; failure taxonomy + fixed eval; **not** SOTA; single-scene limitation.

2. **Introduction** — Audience (deployers, auditors); **contributions** (bulleted): comparative taxonomy, fixed 10-test-image protocol, 7-row supporting table, practitioner guidance, reproducibility.

3. **Related Work** — NeRF; 3DGS; robustness / evaluation; sparse/few-shot (future); gap paragraph — see [RELATED_WORK.md](RELATED_WORK.md).

4. **Dataset and protocol** — WRIVA citation; fixed train/val/test; same 10 test stems across methods and capture budgets; COLMAP train-only SfM rule; cite [SPLIT_PROTOCOL_V2.md](SPLIT_PROTOCOL_V2.md), [PAPER_PROTOCOL.md](PAPER_PROTOCOL.md).

5. **Methods** — Seven rows: pose source (WRIVA / COLMAP / VGGT) × renderer (Nerfacto / Splatfacto) + FSGR; metrics; render export — [METHODS_PRACTITIONER.md](METHODS_PRACTITIONER.md).

6. **Results**  
   - **6.1** **Failure taxonomy** (lead) — tags, severity, GT|pred panels; [FIGURE_PLAN.md](FIGURE_PLAN.md), [TAG_DEFINITIONS.md](TAG_DEFINITIONS.md).  
   - **6.2** **Table 1** — 7 rows × PSNR/SSIM/LPIPS at 100% train ([PAPER_TABLE_7ROW.md](PAPER_TABLE_7ROW.md)).  
   - **6.3** **PSNR vs LPIPS** — NeRF vs 3DGS on WRIVA rows (rows 1–2); same stems.  
   - **6.4** **Pose error narrative** — compare rows 1 vs 3 vs 5 (NeRF) and 2 vs 4 vs 6 (3DGS) when COLMAP/VGGT jobs complete.  
   - **6.5** **Capture stress** — rows 1, 2, 7 at 75% vs 100% (appendix or §6.5).  
   - **6.6** Worst-stem overlap — [worst_k_overlap_locked_v2_explicit.md](worst_k_overlap_locked_v2_explicit.md).

7. **Discussion / practitioner takeaways** — [PRACTITIONER_TAKEAWAYS.md](PRACTITIONER_TAKEAWAYS.md).

8. **Limitations** — [LIMITATIONS_AND_VENUE.md](LIMITATIONS_AND_VENUE.md).

9. **Conclusion** — Recap + future work (more scenes, 75% for all pose sources).

10. **Appendix** — [REPRODUCIBILITY_APPENDIX.md](REPRODUCIBILITY_APPENDIX.md); full job IDs from [METRICS_LOCKED_V2.md](METRICS_LOCKED_V2.md).

---

## One-sentence hooks

| Section | Hook |
|---------|------|
| Intro | “We study **when** standard pipelines fail, not **which** wins a leaderboard.” |
| Results §6.1 | “**Failure modes** differ by pipeline; shared hard stems show scene limits, not just algorithm choice.” |
| Results §6.2 | “The factorial table **supports** the qualitative story—it is not the contribution.” |
| Discussion | “**Metrics** are necessary but **insufficient** for deployment decisions.” |
