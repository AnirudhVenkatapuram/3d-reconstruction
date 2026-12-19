"""CPU subprocess bridge for the pinned legacy B2 configuration constructor.

The child constructs only a TrainerConfig and never initializes a model/GPU.
The resulting pickle is accepted only from a fresh, exclusive task directory
after all child/source/input checks; never load arbitrary untrusted pickle.
"""
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent.parent / '20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
LEGACY_MANIFEST_SHA = '75bb0c10578ca92a133ccffb0763aa8adc9956739aaa84c8c7474cc8d0022b88'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def _pin(path, spec):
    path = Path(path).resolve(strict=True)
    if spec['source_and_input_sha256'].get(str(path)) != sha(path):
        raise RuntimeError('missing or mismatched pinned source/input: ' + str(path))
    return path


def _save_text(path, value):
    with Path(path).open('x') as f:
        f.write(value); f.flush(); os.fsync(f.fileno())


def construct_in_subprocess(spec):
    """Produce one CPU-only configuration; spec and launch still unreleased."""
    worker = _pin(ROOT/'legacy_config_worker.py', spec)
    manifest = _pin(LEGACY/'SOURCE_PIN.json', spec)
    if sha(manifest) != LEGACY_MANIFEST_SHA:
        raise RuntimeError('legacy source manifest changed')
    python = Path(spec['python_executable']).resolve(strict=True)
    if python != Path(sys.executable).resolve(strict=True) or sha(python) != spec['python_executable_sha256']:
        raise RuntimeError('CPU constructor interpreter is not the frozen interpreter')
    timeout = spec.get('legacy_constructor_timeout_seconds')
    if type(timeout) is not int or not 0 < timeout <= 600:
        raise RuntimeError('invalid CPU constructor timeout')
    probe_dir = Path(spec['output_dir']).resolve(strict=True)
    work = Path(spec['legacy_constructor_output_dir']).resolve()
    if work.parent != probe_dir or work.exists():
        raise RuntimeError('legacy worker output must be a new direct child of probe output')
    work.mkdir(mode=0o700, exist_ok=False)
    command = [str(python), str(worker), '--capture', spec['capture'], '--seed', str(spec['seed']),
               '--arm', spec['arm'], '--output-dir', str(work)]
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = ''; env['OMP_NUM_THREADS'] = '1'
    try:
        child = subprocess.run(command, env=env, text=True, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        _save_text(work/'SUBPROCESS_TIMEOUT.txt', repr(exc))
        raise RuntimeError('legacy CPU configuration subprocess timed out') from exc
    _save_text(work/'SUBPROCESS_STDOUT.txt', child.stdout)
    _save_text(work/'SUBPROCESS_STDERR.txt', child.stderr)
    if child.returncode != 0: raise RuntimeError('legacy CPU configuration subprocess failed')
    result = json.loads((work/'result.json').read_text())
    if (result.get('status') != 'CPU_CONFIG_ONLY_NO_TRAINING' or result.get('trainer_setup') is not False or
        result.get('gpu_used') is not False or result.get('capture') != spec['capture'] or result.get('seed') != spec['seed'] or result.get('arm') != spec['arm'] or
        result.get('legacy_manifest_sha256') != LEGACY_MANIFEST_SHA or result.get('build_receipt', {}).get('execution') != 'HARD_BLOCKED'):
        raise RuntimeError('legacy CPU constructor receipt mismatch')
    row = result['row']; source_root = Path(result['source_root']).resolve(strict=True)
    if source_root != Path(spec['historical_source_root']).resolve(strict=True):
        raise RuntimeError('legacy source root differs from frozen specification')
    source_plan = _pin(row['source_plan'], spec)
    if sha(source_plan) != row['source_plan_sha256'] or source_root != (source_plan.parent/'source').resolve(strict=True):
        raise RuntimeError('legacy source plan/root mismatch')
    source_plan_data = json.loads(source_plan.read_text())
    for name, expected in source_plan_data['source_sha256'].items():
        path = (source_root/name).resolve(strict=True)
        if not path.is_relative_to(source_root) or _pin(path, spec) != path or sha(path) != expected:
            raise RuntimeError('legacy source snapshot changed: ' + name)
    config_data = (work/'config.pickle').read_bytes()
    if hashlib.sha256(config_data).hexdigest() != result['config_pickle_sha256']:
        raise RuntimeError('generated configuration bytes changed')
    fsgr_root = (source_root/'python').resolve(strict=True)
    sys.path.insert(0, str(fsgr_root))
    import fsgr
    if not Path(fsgr.__file__).resolve().is_relative_to(fsgr_root):
        raise RuntimeError('FSGR imported outside frozen source')
    from nerfstudio.engine.trainer import Trainer
    # Trusted local subprocess output only; never unpickle a supplied file.
    config = pickle.loads(config_data)
    if config._target is not Trainer:
        raise RuntimeError('generated configuration target is not actual native Trainer')
    return config, result


def legacy_module(name, spec):
    if name not in ('real_prefix_restore', 'pinned_initialization', 'audited_sources'):
        raise ValueError('legacy source module not approved')
    manifest_path = _pin(LEGACY/'SOURCE_PIN.json', spec)
    if sha(manifest_path) != LEGACY_MANIFEST_SHA: raise RuntimeError('legacy manifest changed')
    declared = json.loads(manifest_path.read_text())
    path = _pin(LEGACY/(name+'.py'), spec)
    if sha(path) != declared.get(name+'.py'):
        raise RuntimeError('legacy module differs from frozen manifest')
    module_spec = importlib.util.spec_from_file_location('_b2_isolated_'+name, path)
    if module_spec is None or module_spec.loader is None: raise RuntimeError('cannot load isolated legacy source')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def runtime_dependencies(spec):
    import torch
    from nerfstudio.engine.callbacks import TrainingCallbackLocation
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.models.splatfacto import SplatfactoModel
    from fsgr.model import FsgrModel
    import fsgr.research.paired_state as state
    from fsgr.research.controls import rebind_loaded_optimizer_parameters
    for obj in (Trainer, SplatfactoModel, FsgrModel, state.component_digests, rebind_loaded_optimizer_parameters):
        source = inspect.getsourcefile(obj)
        if source is None: raise RuntimeError('runtime dependency source unavailable')
        _pin(source, spec)
    primitives = SimpleNamespace(load_sidecar=lambda p: torch.load(p, weights_only=False),
        rebind=rebind_loaded_optimizer_parameters, restore_sidecar=state.restore_sidecar,
        restore_rng=state.restore_rng, component_digests=state.component_digests,
        state_digest=state.state_digest, before_location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION,
        autocast=lambda trainer: torch.autocast(device_type='cuda', enabled=trainer.mixed_precision))
    return SimpleNamespace(Trainer=Trainer, native_class=SplatfactoModel, wrapper_class=FsgrModel,
                           primitives=primitives, state=state)
