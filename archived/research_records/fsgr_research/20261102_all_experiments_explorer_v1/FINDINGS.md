# All recorded FSGR experiments: inventory

Snapshot UTC: 2026-11-02T18:12:45.106035+00:00
Evaluation records: 799; declared rows without final scores: 348.
AUTH-94 scored endpoints: 90/94; scheduler: {'COMPLETED': 90, 'RUNNING': 4}.
Existing scored PNG hashes checked: 7260; mismatches: 0.

## Three-seed mean wins against the identified native reference

| Study | Protocol | Variant | Native | Variant | Seeds won | View pairs won | Strict metadata |
|---|---|---|---:|---:|---:|---:|---|
| 20261029_t04_dropout_diagnostic_replication_v1 | t04/heldout | drop_zero_repeat | 0.406395 | 0.370207 | 3/3 | 28/45 | True |
| 20261028_t02_quota_attention_v2 | t02/heldout | quota_shifted | 0.306935 | 0.271641 | 3/3 | 5/15 | True |
| 20261028_t02_quota_attention_v2 | t02/heldout | quota_error | 0.306935 | 0.277644 | 3/3 | 11/15 | True |
| 20261028_t02_quota_attention_v2 | t02/heldout | quota_uniform | 0.306935 | 0.280036 | 3/3 | 10/15 | True |
| 20261029_t02_dropout_attention_v1 | t02/heldout | attention_error_zero | 0.306935 | 0.283284 | 3/3 | 7/15 | True |
| 20261101_t04_paired_growth_attribution_v1 | t04/heldout | quota_shifted | 0.391381 | 0.371511 | 3/3 | 22/45 | True |
| 20261028_t04_attention_transport_v1 | t04/heldout | shifted_attention_error_adc | 0.406395 | 0.396632 | 3/3 | 28/45 | True |

Historical test evaluations are displayed from existing artifacts only; no new tests scored.
Canary/probe/continuation/legacy evaluations are distinct from full independent training runs.
No matches are invented where native reference, GT identities or seed provenance are uncertain.
Three seeds at one campus are not independent-site confirmation. Reused native references are labeled.
Lower DreamSim is a descriptive win, not significance, improved geometry or an identified mechanism.

Full source links/settings, all negative rows, per-image scores and unpaired records are in index.html, DATA.json, all_runs.csv and COVERAGE.json.
