# B2 actual-setup provider candidate

Owner: trainer integration worker; date 2026-11-07. Status: NOT RELEASED.

`provider.py` implements an auditable candidate for the separately blocked
`b1_probe_entrypoint_20261107_v1/probe.py` provider contract. It deliberately
refuses execution at `PROVIDER_IMPLEMENTATION_READY = False`, even before
checking the prospective master receipt. Its prospective path would:

1. Recheck the master receipt and exact on-disk spec via `release_gate.check`.
2. Require a fresh setup directory under an approved output root.
3. Build the source-pinned legacy `campaign_worker.task_row` / `integrated_driver.prepare`
   F configuration as a constructor only; validate selected B2 model, map-off,
   training range and precision fields.
4. Verify paired-prefix metadata, checkpoint and sidecar bytes against the
   frozen identities and construct a fresh diagnostic Trainer subclass that
   blocks ordinary `train` and `train_iteration` calls.
5. Call actual `Trainer.setup(test_mode='test')` under the prior
   `campaign_worker.initialization_guard` / `pinned_native_initialization`
   ledger, check that the loaded training step is 1001, and bind the actual
   `real_prefix_restore.make_real_prefix_verifier` closure. The separately
   gated probe—not this provider—would run that verifier and then the candidate
   fitting-only teacher and route controls. Loading the test split for setup is
   not permission to use test RGB for fitting, teacher context, or selection.

`test_provider.py` passes three fake-config CPU tests covering default refusal,
selected recipe checks and unsupported arm/map refusal. No actual Trainer
constructor/setup, prefix loading, teacher, GPU, fitting or jobs were performed.

Required next work before any prospective release: (1) freeze and independently
audit every executable/backend/config/data/teacher input and the full B2 config;
(2) implement B2-specific pre/post and operation-level 5M population guard with
failure markers—the prior `resource_guard.py` accepts only U2 task IDs and
cannot silently be reused; (3) enforce actual Slurm wall time and global GPU
accounting, including setup, failure and CPU-copy overhead; (4) resolve the
guide alias/cache identity, training-camera mapping and teacher exposure;
(5) verify real restored optimizer bindings, first RGB, loss, RNG/cameras and
native/wrapper controls; (6) test actual CUDA gradient/absgrad and callback
parity, then profile at a genuine growth event and later population. Existing
probe timing covers an instrumented step 1001 only and is not representative.
The historical first-forward loss hash is the full loss dictionary; it is not
a separate historical photometric scalar. Neither provider nor probe is a B1
PASS or scientific release, and neither supplies a live executable job script.
