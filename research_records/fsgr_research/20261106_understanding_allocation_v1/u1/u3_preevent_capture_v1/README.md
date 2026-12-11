# U3 native pre-event capture candidate

Status: UNRELEASED. `capture.py` wraps native `_grow_gs` and captures a state at the selected event before calling original growth. It records model, optimizer, scheduler, scaler, paired sidecar, parameter gradients, detached renderer info, projected gradient/absgrad and module modes. The snapshot deliberately does not preserve the autograd graph: later optimizer steps require a fresh forward. It writes a new file and a separate hash receipt, without overwriting old evidence.

Three CPU synthetic tests passed: correct capture occurs before growth, missing absgrad stops growth, and exceptions restore the patched method without hiding the original error. Initial test attempts failed due to a wrong relative path and a test-file syntax error; those were corrected before the passing run. No GPU or Slurm job ran.

This is not integrated into U2 science or a complete restore implementation. Callback ordering, source/input/device pins, event IDs, complete Python/cache/alias state and camera/RNG preservation must be independently audited. `deepcopy` of GPU state can consume significant device memory; resource use and noninterference are untested. A partial file or missing receipt is invalid. Do not freeze or release this candidate without real correctness checks.

SHA-256 capture.py: `53fcb77cd548ba823c293ed9591900804df5466bafbc0c361793f07b720b7c3b`; test_capture.py: `813810a85dce7040f71e53eb6b9f57a6d89f3314dbb93a7b2c3a53abb346a311`.
