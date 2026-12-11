"""Unreleased N/Z source-origin and entry-signature checks."""
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys
import launch_authority
import release_gate

ROOT = Path(__file__).resolve().parent
MODULES = ('release_gate', 'probe_nz', 'resource_guard', 'durable', 'legacy_bridge', 'native_step', 'source_guard')


def _locked(path, pins):
    path = str(Path(path).resolve(strict=True))
    if pins.get(path) != release_gate.sha256(path): raise RuntimeError('runtime source not frozen: ' + path)
    return Path(path)


def verify(spec, provider_path):
    pins = spec['source_and_input_sha256']; _locked(ROOT/'legacy_config_worker.py', pins)
    authority = Path(launch_authority.__file__).resolve()
    if authority.parent != ROOT or str(authority) in pins:
        raise RuntimeError('launcher authority is external to spec but must be co-located')
    loaded = {}
    for name in MODULES:
        existing = sys.modules.get(name)
        if existing is not None and Path(existing.__file__).resolve().parent != ROOT:
            raise RuntimeError('module already imported from another snapshot: ' + name)
        module = importlib.import_module(name); path = _locked(module.__file__, pins)
        if path.parent != ROOT: raise RuntimeError('module resolved outside N/Z snapshot: ' + name)
        loaded[name] = module
    if tuple(inspect.signature(loaded['probe_nz'].run_one_step).parameters) != ('receipt_path', 'spec_path', 'provider_path', 'output_dir'):
        raise RuntimeError('stale N/Z probe signature')
    path = _locked(provider_path, pins)
    if path.parent != ROOT or path.name != 'provider_nz.py': raise RuntimeError('provider not in N/Z snapshot')
    module_spec = importlib.util.spec_from_file_location('_nz_provider_preflight', path)
    if module_spec is None or module_spec.loader is None: raise RuntimeError('provider loader unavailable')
    provider = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(provider)
    if tuple(inspect.signature(provider.build).parameters) != ('spec',): raise RuntimeError('stale N/Z provider signature')
    return {'status': 'SOURCE_WIRING_ONLY', 'module_count': len(loaded)}
