# Numerical parity disposition

The eight event probes passed threshold-intervention checks but the frozen cross-run parameter-update gate failed in three comparisons. Maximum absolute difference is 0.00018453598 for two C00 log-scale entries; all first-step gradient comparisons pass.

Job 22767124 loaded the frozen prefix optimizer state and replayed the captured gradients with PyTorch Adam on CPU. The observed GPU parameter differences were reproduced exactly (CPU replay versus each corresponding GPU update error <=4.77e-7). The affected gradients are about 1e-14; scale Adam uses eps=1e-15.

Conclusion: optimizer sensitivity to near-zero gradients accounts for the observed discrepancy. Frozen max-absolute gate 1e-4 remains FAILED. No tolerance change or scientific parity pass is claimed. The same-state threshold options in each step1100 callback use exactly the same current gradient and aligned/error threshold accumulators; their candidate masks and actual clone/split counts differ. Thus the intervention is identified as the only varying growth operation in this step-local probe. Full fits are reported with the independent-run numerical jitter limitation.

See `../attention_explanation_20261110_v1/PROBE_AUDIT.json` and `DIAGNOSIS.json`.
