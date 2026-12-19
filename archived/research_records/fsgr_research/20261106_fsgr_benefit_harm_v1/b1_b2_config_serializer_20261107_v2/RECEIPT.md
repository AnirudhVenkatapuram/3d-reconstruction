# B2 full-config serializer candidate v2 — paused target descriptor

Owner `/root/data_teacher`, 7 November 2026. Status: **CPU-TESTED CANDIDATE,
NOT A FULL CONFIG LOCK, NOT RELEASED**. The v1 selected-observation lock and
serializer remain unchanged. No actual 24-config serialization, GPU, job,
model setup, fitting or quality outcome was performed.

This version permits exactly one previously rejected local class:
`prepare.<locals>.B2PausedTrainer` from the source-pinned
`b1_b2_prepared_harness_20261107_v1/prepare_b2.py` factory. It emits an explicit
`source_pinned_factory_target` descriptor with factory path/hash, local target
qualified name, pinned `nerfstudio.engine.trainer.Trainer` base and source
hash, Python cache tag and separate source-derived method-code digests. It
does not assert the target is importable by that local qualified name or grant
execution authority.

Before accepting the class it verifies the factory file bytes, source module
path and namespace, factory bytecode against code compiled from the pinned
source, expected real `Trainer` base and source digest, exact method names and
their code, absence of closures/default arguments, and absence of unexpected
class attributes. Any other local callable or class still fails. As in v1,
unrepresented dataclass fields, opaque types, nonfinite values, non-string
mapping keys, shared references and cycles are refused rather than dropped.
The descriptor checks code/source identity within its process; it is not a
security boundary against arbitrary code execution, proof that a real factory
event occurred, a source/environment lock, or proof of runtime state.

Three CPU test methods passed with CUDA hidden. One called the **real pinned
`prepare()` source function** using synthetic checkpoint metadata, model
configuration and monkeypatched constructor dependencies; it generated the
legitimate local paused class without creating or setting up a trainer. The
serializer accepted that target. Other tests refused a spoofed module path,
changed method, closure-bearing method, incorrect base, extra class attribute,
other local class/lambda, nonfinite values, opaque sets, cycles, aliases,
dynamic dataclass attributes and non-string keys. Stable mapping order and
list/tuple distinction were also checked. The fixture does not establish that
the actual 24 constructed configs serialize successfully.

The factory code digest is Python-bytecode/interpreter dependent, so a frozen
runtime must pin the actual interpreter and source. The descriptor requires the
factory module to be registered in `sys.modules` and to resolve to the exact
pinned source path. A loader that creates an unregistered module will fail
closed; do not bypass this with a name-only descriptor. All other nested config
objects and aliases must still be audited against the strict serializer. Actual
configuration hashes, runtime state, source/environment locks, B1 decision and
GPU correctness remain absent. `SHA256SUMS` pins these new files only.
