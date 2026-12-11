# AUTH-94 campaign complete

Checked UTC: 2026-11-05T21:11:07.080656+00:00.

All94 declared final fits are complete and independently verified;0 failed fits or endpoint-audit failures. All four block collectors and combined collector22260827 completed successfully. All saved final-report rows match original metric and audit JSON;1540 scored PNG hashes verified.

| Block | Complete |
|---|---:|
| t02 shared-state growth |30/30|
| t04 shared-state growth |30/30|
| Feature interactions/replication |32/32|
| Live feature-graph zero controls |2/2|

## Last four held-out results

| Setting | Native | Native repeat | Candidate | Main comparison |
|---|---:|---:|---:|---|
| Feature-only beta1e-5, seed43 |.298380|.269547|.263361|Lower than both native and both disabled runs|
| Feature-only beta1e-5, seed44 |.291684|.307920|.271407|Lower than both native runs; disabled repeat.255806 is better|
| L1+feature, seed42 |.267265|not run|.312437|Worse than native and L1-only.255839/repeat.288000|
| Density+feature, seed42 |.267265|not run|.325791|Worse than native; better than density-only.350260/repeat.378860|

Native seed42 is the reused feature-discovery reference. Feature-only seed42 discovery.310540 lost to native.267265; the fresh seed43/44 gains therefore do not establish a3/3 initial-seed result. These are descriptive validation comparisons, not significance or a causal feature mechanism.

Execution and collection are finished. Detailed growth/feature mechanism attribution, final image/human review and manuscript synthesis remain open; no new experiments are launched by this audit. The2November explorer and portable ZIP remain dated90/94 snapshots and are not the authoritative final94-fit report.

Final results: `../20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.md` and `.json`. Audit: `STATUS.json`, `sacct.txt`, `FINAL_REPORT_PARITY.json`.
