"""Unreleased actual native N / disabled-wrapper Z one-step probe."""
from contextlib import contextmanager
import importlib.util
import inspect
import math
import os
from pathlib import Path
import time
import traceback
import types
import torch
import durable
import legacy_bridge
import release_gate
import resource_guard
import native_step

PROBE_IMPLEMENTATION_READY = False


def _require_runtime(spec):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_ACCOUNT') != 'ml_at_uva':
        raise RuntimeError('ml_at_uva Slurm allocation required')
    partition = os.environ.get('SLURM_JOB_PARTITION')
    if partition not in ('gpu', 'gpu-rivanna') or partition != spec.get('partition_exact'):
        raise RuntimeError('incorrect GPU partition')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('one visible GPU required')
    if torch.cuda.get_device_name(0) != 'NVIDIA RTX A6000': raise RuntimeError('NVIDIA RTX A6000 required')


def _locked_source(obj, spec):
    path = inspect.getsourcefile(obj)
    if not path: raise RuntimeError('source path missing')
    path = str(Path(path).resolve())
    if spec['source_and_input_sha256'].get(path) != release_gate.sha256(path):
        raise RuntimeError('runtime source is not locked: ' + path)


def _tensor(t):
    if not isinstance(t, torch.Tensor) or not torch.isfinite(t).all(): raise RuntimeError('invalid diagnostic tensor')
    return t.detach().cpu().clone()


@contextmanager
def observe_native_step(trainer, step):
    model = trainer.pipeline.model; strategy = model.strategy
    original_step = trainer.optimizers.optimizer_scaler_step_some
    original_adc = strategy.step_post_backward
    had_step = 'optimizer_scaler_step_some' in vars(trainer.optimizers); own_step = vars(trainer.optimizers).get('optimizer_scaler_step_some')
    had_adc = 'step_post_backward' in vars(strategy); own_adc = vars(strategy).get('step_post_backward')
    applied, consumed = {}, {}
    def optimizer_step(*args, **kwargs):
        if applied: raise RuntimeError('duplicate optimizer step')
        for name, parameter in model.named_parameters():
            if parameter.grad is not None: applied[name] = _tensor(parameter.grad)
        if not applied: raise RuntimeError('no parameter gradients')
        return original_step(*args, **kwargs)
    def adc_step(*args, **kwargs):
        if consumed or args or kwargs.get('step') != step or kwargs.get('info') is not model.info:
            raise RuntimeError('unexpected native ADC callback')
        projected = model.info['means2d']
        consumed['absolute'] = _tensor(getattr(projected, 'absgrad', None))
        consumed['radii'] = _tensor(model.info['radii'])
        return original_adc(*args, **kwargs)
    trainer.optimizers.optimizer_scaler_step_some = optimizer_step
    strategy.step_post_backward = adc_step
    try:
        yield applied, consumed
        if not applied or not consumed: raise RuntimeError('native optimizer or ADC was not observed')
    finally:
        if had_step: trainer.optimizers.optimizer_scaler_step_some = own_step
        elif 'optimizer_scaler_step_some' in vars(trainer.optimizers): del trainer.optimizers.optimizer_scaler_step_some
        if had_adc: strategy.step_post_backward = own_adc
        elif 'step_post_backward' in vars(strategy): del strategy.step_post_backward


def restore_and_observe_first(trainer, verifier, state):
    """Observe first photo scalar while historical whole-dictionary check runs."""
    model = trainer.pipeline.model
    names = ('get_loss_dict', 'get_outputs')
    originals = {name: (name in vars(model), vars(model).get(name)) for name in names}
    original_loss, original_outputs = model.get_loss_dict, model.get_outputs
    observed, rgb = [], []
    def recording_loss(_model, outputs, batch, metrics_dict=None):
        result = original_loss(outputs, batch, metrics_dict)
        photo = result.get('main_loss')
        if not isinstance(photo, torch.Tensor) or photo.numel() != 1 or not torch.isfinite(photo).all():
            raise RuntimeError('first native photometric loss is missing/nonfinite')
        if 'perceptual_vggt' in result: raise RuntimeError('unexpected feature loss in N/Z')
        observed.append({'value': float(photo.detach().cpu().item()), 'sha256': state.state_digest(photo)})
        return result
    def recording_outputs(_model, camera):
        outputs = original_outputs(camera)
        if not isinstance(outputs.get('rgb'), torch.Tensor) or not torch.isfinite(outputs['rgb']).all():
            raise RuntimeError('first native RGB missing/nonfinite')
        rgb.append(state.state_digest(outputs['rgb']))
        return outputs
    model.get_loss_dict = types.MethodType(recording_loss, model)
    model.get_outputs = types.MethodType(recording_outputs, model)
    try:
        restored = verifier(trainer)
    finally:
        for name, (had_own, old_own) in originals.items():
            if had_own: setattr(model, name, old_own)
            elif name in vars(model): delattr(model, name)
    if len(rgb) != 1 or len(observed) != 1 or restored.get('photo_loss_sha256_new') != observed[0]['sha256']:
        raise RuntimeError('first photo observation does not match verifier')
    if restored.get('first_photo_loss_basis') != 'same-source whole native loss dictionary digest':
        raise RuntimeError('historical whole-loss digest basis missing')
    return restored, {'rgb_sha256': rgb[0], 'photo': observed[0]}


def run_one_step(*, receipt_path, spec_path, provider_path, output_dir):
    spec, _ = release_gate.check(receipt_path, spec_path)
    if not PROBE_IMPLEMENTATION_READY: raise RuntimeError('NOT RELEASED: N/Z probe is not reviewed')
    _require_runtime(spec)
    pins = spec['source_and_input_sha256']; root = Path(__file__).resolve().parent
    for path in (Path(__file__), Path(release_gate.__file__), Path(provider_path), Path(resource_guard.__file__),
                 Path(durable.__file__), Path(legacy_bridge.__file__), Path(native_step.__file__), root/'legacy_config_worker.py'):
        path = str(path.resolve())
        if pins.get(path) != release_gate.sha256(path): raise RuntimeError('probe source is not locked: ' + path)
    output = Path(output_dir)
    if output.resolve() != Path(spec['output_dir']).resolve(): raise RuntimeError('output path differs from spec')
    output.mkdir(parents=False, exist_ok=False)
    record = {'status': 'FAIL', 'phase': 'B2_CORRECTNESS', 'arm': spec['arm'], 'task_id': spec['task_id'],
              'capture': spec['capture'], 'seed': spec['seed'], 'repeat': spec['repeat'], 'step': 1001,
              'context': 'off', 'engine': 'splatfacto', 'objective': 'vggt',
              'source_and_input_sha256': pins, 'slurm_id': os.environ['SLURM_JOB_ID'],
              'accounting_state': 'RUNNING_AT_PROBE', 'scientific_fit': False}
    try:
        modspec = importlib.util.spec_from_file_location('_b2_nz_provider', provider_path)
        if modspec is None or modspec.loader is None: raise RuntimeError('provider source unavailable')
        provider = importlib.util.module_from_spec(modspec); modspec.loader.exec_module(provider)
        _locked_source(provider.build, spec)
        bundle = provider.build(spec); trainer, state, verifier = bundle['trainer'], bundle['state'], bundle['prefix_verifier']
        from nerfstudio.engine.trainer import Trainer
        for obj in (Trainer.train_iteration, state.component_digests, verifier, bundle['expected_model_class']): _locked_source(obj, spec)
        if type(trainer) is not bundle['expected_trainer_class'] or type(trainer.pipeline.model) is not bundle['expected_model_class']:
            raise RuntimeError('native/wrapper model or trainer identity mismatch')
        model = trainer.pipeline.model
        if spec['arm'] == 'Z' and getattr(model, '_vggt', None) is not None: raise RuntimeError('unexpected teacher')
        restored, first_forward = restore_and_observe_first(trainer, verifier, state)
        if restored.get('checkpoint_sha256') != spec['checkpoint_sha256'] or restored.get('sidecar_sha256') != spec['sidecar_sha256']:
            raise RuntimeError('restored source hashes differ')
        for key in ('component_digests_verified', 'first_rgb_verified', 'first_photo_loss_verified'):
            if restored.get(key) is not True: raise RuntimeError('required restore check missing: ' + key)
        first_state = state.component_digests(trainer); start = time.monotonic()
        iteration_photo = {}
        def check_result(result):
            if not isinstance(result, tuple) or len(result) != 3: raise RuntimeError('unexpected native iteration output')
            losses = result[1]
            if not isinstance(losses, dict): raise RuntimeError('native loss dictionary missing')
            photo = losses.get('main_loss')
            if not isinstance(photo, torch.Tensor) or photo.numel() != 1 or not torch.isfinite(photo).all():
                raise RuntimeError('iteration photometric loss missing/nonfinite')
            if 'perceptual_vggt' in losses: raise RuntimeError('unexpected feature loss')
            iteration_photo.update(value=float(photo.detach().cpu().item()), sha256=state.state_digest(photo))
        with durable.resource_sinks(output) as (abort, event):
            with resource_guard.guarded_callbacks(trainer, task_id=spec['task_id'], abort_sink=abort, event_sink=event):
                _, observations = native_step.run_one(trainer, step=1001, before=bundle['before'], after=bundle['after'],
                    iteration=lambda current, step: Trainer.train_iteration(current, step),
                    observer=lambda: observe_native_step(trainer, 1001), result_check=check_result)
        if spec['arm'] == 'Z' and getattr(model, '_vggt', None) is not None: raise RuntimeError('teacher loaded during disabled wrapper')
        torch.cuda.synchronize(); elapsed = time.monotonic() - start
        if elapsed > spec['max_gpu_seconds']: raise RuntimeError('probe budget exceeded')
        tensors = {'applied_gradients': observations[0], 'adc_consumed': observations[1]}
        with (output/'diagnostic_tensors.pt').open('xb') as f:
            torch.save(tensors, f); f.flush(); os.fsync(f.fileno())
        record.update(status='OBSERVED_NEEDS_PAIRED_AUDIT', restored=restored,
            first_forward=first_forward, iteration_photo=iteration_photo, first_state=first_state,
            after_state=state.component_digests(trainer), instrumented_iteration_seconds=elapsed,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            timing_scope='one instrumented iteration; not full-fit or growth-event timing')
    except BaseException as exc:
        record.update(error=repr(exc), traceback=traceback.format_exc()); raise
    finally: durable.write_once(output/'receipt.json', record)
    return record
