# B2 one-step correctness probe candidate

Owner: trainer integration worker; 2026-11-07. Status: NOT_RELEASED.

This source snapshot supplies a one-iteration candidate and a same-state
four-arm comparison. It is double blocked: `APPROVED_RECEIPT_SHA256` is None
and `PROBE_IMPLEMENTATION_READY` is False. Replacing either requires a new
reviewed source version; no B1 decision or GPU permission follows from tests.

If later completed and released, the candidate checks a master receipt and
frozen spec hashes, source/input hashes, Slurm identity and actual A6000; it
expects a separately pinned provider to construct the real trainer and genuine
prefix verifier; verifies restoration receipt and installs teacher/route
controls; then observes the native Trainer iteration and ADC callback at step
1001. It captures photo/combined projected signed and absolute gradients,
radii, parameter gradients and consumed ADC statistics. It checks extra
backwards for component/RNG and existing parameter-gradient mutations. The
paired auditor compares same-state captures, applied parameter gradients,
and chosen ADC tensors for C00/C01/C10/C11, using fixed tolerances. These
are diagnostic CPU copies, not held-out outcomes.

CPU-only tests passed: 3 release gate tests, 2 fake-observer tests and 3
fake-paired-audit tests. No actual model, trainer, teacher, rasterizer, GPU,
prefix restore, scientific fit or Slurm job was run here. The release tests
temporarily patch the receipt pin in the test process only.

Critical gaps: no actual provider is implemented; B1 has not passed; no 5M
growth interception or hard GPU wall-time/accounting enforcement is wired;
the candidate's timer detects an overrun only afterwards. Extra diagnostics and
CPU copies distort measured runtime. Step 1001 cannot establish timing across a
growth event or at a later Gaussian population. Native/wrapper, map, scalar,
full-fidelity loss, teacher-data, projected-gradient and state parity all
remain to be verified. No correctness success or scientific release follows.
The current prepared B2 Trainer intentionally blocks setup, so a new reviewed
runtime provider and an explicit, hash-pinned release are required.
