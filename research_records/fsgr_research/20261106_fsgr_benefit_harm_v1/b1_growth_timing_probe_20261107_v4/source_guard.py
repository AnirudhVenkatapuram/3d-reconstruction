"""Child module-origin and B2 provider/control signature checks.

Called only after the frozen release gate has checked the whole source/input
map. Module identity checks do not attest to a real GPU trainer or teacher.
"""
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys
import launch_authority
import release_gate

ROOT = Path(__file__).resolve().parent
MODULES = ('release_gate', 'probe', 'control_scope', 'integration', 'route_adapter',
           'route_contract', 'teacher_data_guard', 'resource_guard', 'durable',
           'catalog', 'runtime_binding', 'attestation', 'teacher_attest', 'legacy_bridge', 'growth_runtime', 'source_guard')
CONTROL_PARAMS = ('trainer', 'arm', 'sources', 'task_id', 'abort_sink', 'event_sink',
    'rng_state', 'restore_rng', 'state_digest', 'restored_receipt', 'expected_model_class',
    'after_location', 'atol', 'rtol', 'input_catalog', 'expected_cache_class', 'expected_teacher_class', 'teacher_spec')


def _locked(path, pins):
    path = str(Path(path).resolve(strict=True))
    if pins.get(path) != release_gate.sha256(path):
        raise RuntimeError('runtime module source not frozen: ' + path)
    return Path(path)


def verify(spec, provider_path):
    pins = spec['source_and_input_sha256']
    _locked(ROOT/'legacy_config_worker.py', pins)
    authority = Path(launch_authority.__file__).resolve()
    if authority.parent != ROOT or str(authority) in pins:
        raise RuntimeError('launcher authority is external to spec but must be co-located')
    loaded = {}
    for name in MODULES:
        existing = sys.modules.get(name)
        if existing is not None and Path(existing.__file__).resolve().parent != ROOT:
            raise RuntimeError('module already imported from another snapshot: ' + name)
        module = importlib.import_module(name)
        path = _locked(module.__file__, pins)
        if path.parent != ROOT:
            raise RuntimeError('module resolved outside unified snapshot: ' + name)
        loaded[name] = module
    if tuple(inspect.signature(loaded['control_scope'].controlled_trainer).parameters) != CONTROL_PARAMS:
        raise RuntimeError('stale teacher-binding control scope signature')
    if tuple(inspect.signature(loaded['probe'].run_growth_timing).parameters) != ('receipt_path', 'spec_path', 'provider_path', 'output_dir'):
        raise RuntimeError('stale probe entry signature')
    path = _locked(provider_path, pins)
    if path.parent != ROOT or path.name != 'provider.py':
        raise RuntimeError('provider not in unified snapshot')
    module_spec = importlib.util.spec_from_file_location('_unified_provider_preflight', path)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError('provider loader unavailable')
    provider = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(provider)
    if tuple(inspect.signature(provider.build).parameters) != ('spec',):
        raise RuntimeError('stale provider entry signature')
    return {'status': 'SOURCE_WIRING_ONLY', 'module_count': len(loaded), 'provider': str(path)}
