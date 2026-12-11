## User concurrency override — 16 November 2026

The user removes the internal16-GPU project-wide maximum and requests no
per-array throttles for future submissions. Use available scheduler/account/QoS
capacity without an internal concurrency cap. This supersedes all earlier
internal two-/sixteen-GPU and array-throttle rules. Existing scientific gates,
per-job resource/time budgets, frozen paired hardware requirements and account
preferences remain in force. Do not bypass scheduler limits or alter frozen
scientific comparisons. Running arrays are unchanged unless explicitly updated.

