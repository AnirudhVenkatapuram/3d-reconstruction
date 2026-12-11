# B3 planning and source lineage — CPU metadata audit

The audit compares all 40 B3 planning rows with the planning ledger and the
completed old B3 configuration receipt, checks source bytes of the current
reconciled provider's declared components, and checks discovery/guide count and
hash-audit receipt metadata. It checks fixed B3 beta, map strength, resource
guard, budget and the absence of a map-off CS discovery estimate. It does not
read image pixels, metrics or checkpoint payloads and cannot release B3.

The old 40-row configuration receipt exercised a previous constructor and a
stand-in feature strategy; it does **not** validate the current B3 reconciled
provider's setup path. The source registry pins the t02 attention-priority
implementation; an independent metadata read found the t04 file has the same
SHA-256, but this does not prove t04 runtime uses it. The B3 driver/probe is
still blocked and the 40 per-row source/input/spec hashes are null.

`test_setup_candidate.py` additionally used the exact source-pinned B3
provider and v7-pure config factory with fabricated config/Trainer instances
across all 40 draft identities. Each returned a fresh config, correct route and
context metadata, zero native map/cap settings before the later strategy
switch, and no execution authority; no output directory, Trainer or model was
created. This tests config composition, not actual 40 train configurations or
the restored strategy/callback. The separate metadata checker has four tamper
tests for missing/duplicate rows, premature hashes, failed prior receipt,
missing guide and changed source; all passed.

The current provider has not been connected to the new B2 setup-identity
repair or to an authorized real trainer; its geometry guard requires a frozen
full-frame transform/intrinsics receipt which does not yet exist. Actual map
allocation/shift application, parameter/ADC correctness, teacher, prefix and
GPU behavior remain future checks. No choice of shift or scene may be made from
held-out quality. See `RESULT.json` for exact input and component hashes.
