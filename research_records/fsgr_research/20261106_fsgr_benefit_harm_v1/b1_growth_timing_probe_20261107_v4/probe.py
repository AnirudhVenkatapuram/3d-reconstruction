"""Unreleased B2 growth-callback timing candidate; never a scientific fit.

The provider is a prospective, separately pinned setup implementation. No such
provider or B1 release exists at this version. Do not bypass release_gate.
"""
from contextlib import contextmanager
import importlib.util
import inspect
import json
import os
from pathlib import Path
import time
import traceback

import torch
import route_adapter
import route_contract
import teacher_data_guard
import integration
import resource_guard
import control_scope
import durable
import catalog
import runtime_binding
import attestation
import teacher_attest
import legacy_bridge
import growth_runtime
from control_scope import controlled_trainer
import release_gate

# A reviewed new version must implement and audit resource interception and
# accounting before changing this flag. It is not a scientific release.
PROBE_IMPLEMENTATION_READY = False


def _require_runtime(spec):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_ACCOUNT') != 'ml_at_uva':
        raise RuntimeError('ml_at_uva Slurm allocation is required')
    partition = os.environ.get('SLURM_JOB_PARTITION')
    if partition not in ('gpu', 'gpu-rivanna') or partition != spec.get('partition_exact'):
        raise RuntimeError('GPU partition required')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('exactly one visible CUDA device required')
    if torch.cuda.get_device_name(0) != 'NVIDIA RTX A6000':
        raise RuntimeError('actual NVIDIA RTX A6000 required')


def _source_is_locked(obj, spec):
    filename = inspect.getsourcefile(obj)
    if not filename:
        raise RuntimeError('cannot identify required source')
    source = str(Path(filename).resolve())
    pins = spec['source_and_input_sha256']
    if source not in pins or release_gate.sha256(source) != pins[source]:
        raise RuntimeError('runtime source not locked: ' + source)


def _tensor(t):
    if not isinstance(t, torch.Tensor) or not torch.isfinite(t).all():
        raise RuntimeError('invalid/nonfinite diagnostic tensor')
    return t.detach().cpu().clone()


@contextmanager
def _observe(trainer, primitive, step):
    """Observe capture, optimizer inputs and the statistic actually consumed."""
    model = trainer.pipeline.model
    strategy = model.strategy
    captures, applied, consumed = [], {}, {}
    original_capture = route_adapter.capture
    original_step = trainer.optimizers.optimizer_scaler_step_some
    original_adc = strategy.step_post_backward
    had_step = 'optimizer_scaler_step_some' in vars(trainer.optimizers)
    had_adc = 'step_post_backward' in vars(strategy)
    own_step = vars(trainer.optimizers).get('optimizer_scaler_step_some')
    own_adc = vars(strategy).get('step_post_backward')

    def capture(loss, projected, scale):
        if len(captures) >= 2:
            raise RuntimeError('unexpected extra gradient capture')
        before = primitive.component_digests(trainer)
        grads_before = {name: primitive.state_digest(p.grad) if p.grad is not None else None
                        for name, p in model.named_parameters()}
        signed, absolute = original_capture(loss, projected, scale)
        after = primitive.component_digests(trainer)
        grads_after = {name: primitive.state_digest(p.grad) if p.grad is not None else None
                       for name, p in model.named_parameters()}
        if before != after or grads_before != grads_after:
            raise RuntimeError('extra backward changed protected trainer state')
        radii = model.info.get('radii')
        captures.append({'signed': _tensor(signed), 'absolute': _tensor(absolute), 'radii': _tensor(radii)})
        return signed, absolute

    def optimizer_step(*args, **kwargs):
        if applied:
            raise RuntimeError('duplicate optimizer step')
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                applied[name] = _tensor(parameter.grad)
        if not applied:
            raise RuntimeError('no parameter gradients before optimizer step')
        return original_step(*args, **kwargs)

    def adc_step(*args, **kwargs):
        if consumed or args or kwargs.get('step') != step or kwargs.get('info') is not model.info:
            raise RuntimeError('unexpected ADC callback')
        projected = model.info.get('means2d')
        consumed['absolute'] = _tensor(getattr(projected, 'absgrad', None))
        return original_adc(*args, **kwargs)

    route_adapter.capture = capture
    trainer.optimizers.optimizer_scaler_step_some = optimizer_step
    strategy.step_post_backward = adc_step
    try:
        yield captures, applied, consumed
        if len(captures) != 2 or not applied or not consumed:
            raise RuntimeError('incomplete route, optimizer, or ADC observations')
        if not torch.any(captures[0]['signed'] != captures[1]['signed']):
            raise RuntimeError('feature projected-gradient manipulation was zero')
    finally:
        route_adapter.capture = original_capture
        if had_step:
            trainer.optimizers.optimizer_scaler_step_some = own_step
        elif 'optimizer_scaler_step_some' in vars(trainer.optimizers):
            del trainer.optimizers.optimizer_scaler_step_some
        if had_adc:
            strategy.step_post_backward = own_adc
        elif 'step_post_backward' in vars(strategy):
            del strategy.step_post_backward


def run_growth_timing(*, receipt_path, spec_path, provider_path, output_dir):
    """Execute fixed 1001–1100 correctness/timing after prospective B1 pass.

    The pinned provider must implement build(spec), returning a dict with an
    initialized trainer, genuine pinned prefix verifier, frozen model class,
    teacher source inventory, state primitives and callback locations. That
    provider does not yet exist and must itself enforce the 5M resource guard.
    The caller must discard the trainer, including on failure. No quality is
    evaluated and no scientific checkpoint is saved.
    """
    spec, _ = release_gate.check(receipt_path, spec_path)
    if not PROBE_IMPLEMENTATION_READY:
        raise RuntimeError('NOT RELEASED: resource guard and runtime provider not complete')
    _require_runtime(spec)
    provider_file = str(Path(provider_path).resolve())
    pins = spec['source_and_input_sha256']
    for path in (str(Path(__file__).resolve()), str(Path(release_gate.__file__).resolve()), provider_file,
                 str(Path(route_adapter.__file__).resolve()), str(Path(route_contract.__file__).resolve()),
                 str(Path(teacher_data_guard.__file__).resolve()), str(Path(integration.__file__).resolve()),
                 str(Path(resource_guard.__file__).resolve()), str(Path(control_scope.__file__).resolve()),
                 str(Path(durable.__file__).resolve()), str(Path(catalog.__file__).resolve()),
                 str(Path(runtime_binding.__file__).resolve()), str(Path(attestation.__file__).resolve()),
                 str(Path(teacher_attest.__file__).resolve()), str(Path(legacy_bridge.__file__).resolve()),
                 str(Path(growth_runtime.__file__).resolve()),
                 str((Path(__file__).resolve().parent/'legacy_config_worker.py').resolve())):
        if path not in pins or release_gate.sha256(path) != pins[path]:
            raise RuntimeError('probe/provider source is not locked: ' + path)
    output = Path(output_dir)
    if output.resolve() != Path(spec['output_dir']).resolve():
        raise RuntimeError('output directory differs from approved spec')
    output.mkdir(parents=False, exist_ok=False)
    record = {'status': 'FAIL', 'phase': 'B2_CORRECTNESS', 'probe_kind': 'GROWTH_TIMING', 'arm': spec['arm'], 'task_id': spec['task_id'],
              'capture': spec['capture'], 'seed': spec['seed'], 'start_step': 1001, 'end_step': 1100,
              'repeat': spec['repeat'], 'context': 'off', 'engine': 'splatfacto', 'objective': 'vggt',
              'source_and_input_sha256': spec['source_and_input_sha256'],
              'slurm_id': os.environ['SLURM_JOB_ID'], 'accounting_state': 'RUNNING_AT_PROBE',
              'scientific_fit': False}
    try:
        probe_start = time.monotonic()
        module_spec = importlib.util.spec_from_file_location('_b2_probe_provider', provider_file)
        if module_spec is None or module_spec.loader is None:
            raise RuntimeError('cannot load pinned provider')
        provider = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(provider)
        _source_is_locked(provider.build, spec)
        bundle = provider.build(spec)
        setup_seconds = time.monotonic() - probe_start
        trainer, verifier, state = bundle['trainer'], bundle['prefix_verifier'], bundle['state']
        from nerfstudio.engine.trainer import Trainer
        _source_is_locked(Trainer.train_iteration, spec)
        _source_is_locked(verifier, spec)
        _source_is_locked(state.component_digests, spec)
        _source_is_locked(bundle['expected_cache_class'], spec)
        _source_is_locked(bundle['expected_teacher_class'], spec)
        if not isinstance(trainer, Trainer) or type(trainer) is not bundle['expected_trainer_class']:
            raise RuntimeError('unexpected trainer identity')
        if trainer.mixed_precision or trainer.use_grad_scaler:
            raise RuntimeError('candidate supports only frozen disabled scaler recipe')
        restore_start = time.monotonic()
        restored = verifier(trainer)
        restore_seconds = time.monotonic() - restore_start
        if restored.get('checkpoint_sha256') != spec['checkpoint_sha256'] or restored.get('sidecar_sha256') != spec['sidecar_sha256']:
            raise RuntimeError('restored checkpoint or sidecar identity differs')
        for field in ('component_digests_verified', 'first_rgb_verified', 'first_photo_loss_verified'):
            if restored.get(field) is not True:
                raise RuntimeError('required restored-state verification missing: ' + field)
        first_state = state.component_digests(trainer)
        torch.cuda.synchronize()
        setup_peak_allocated = torch.cuda.max_memory_allocated()
        setup_peak_reserved = torch.cuda.max_memory_reserved()
        baseline_allocated = torch.cuda.memory_allocated()
        baseline_reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with durable.resource_sinks(output) as (abort_sink, event_sink), durable.timing_sink(output) as step_sink:
            with controlled_trainer(trainer, spec['arm'], bundle['sources'], task_id=spec['task_id'],
                    abort_sink=abort_sink, event_sink=event_sink, rng_state=state.rng_state,
                    restore_rng=state.restore_rng, state_digest=state.state_digest,
                    restored_receipt=restored, expected_model_class=bundle['expected_model_class'],
                    after_location=bundle['after'], atol=spec['atol'], rtol=spec['rtol'],
                    input_catalog=bundle['input_catalog'], expected_cache_class=bundle['expected_cache_class'],
                    expected_teacher_class=bundle['expected_teacher_class'], teacher_spec=spec):
                loop = growth_runtime.run_loop(trainer, before_location=bundle['before'], after_location=bundle['after'],
                    run_iteration=lambda current, step: Trainer.train_iteration(current, step),
                    synchronize=torch.cuda.synchronize, first_observer=lambda: _observe(trainer, state, 1001),
                    event_sink=step_sink)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        if elapsed > spec['max_gpu_seconds']:
            raise RuntimeError('probe exceeded prescribed budget; data retained as failure')
        observations = loop.pop('first_observations')
        tensors = {'captures': observations[0], 'applied_gradients': observations[1],
                   'adc_consumed': observations[2]}
        with (output / 'diagnostic_tensors.pt').open('xb') as tensor_file:
            torch.save(tensors, tensor_file)
            tensor_file.flush()
            os.fsync(tensor_file.fileno())
        record.update(status='OBSERVED_NEEDS_PAIRED_AUDIT', restored=restored,
                      first_state=first_state, after_state=state.component_digests(trainer),
                      setup_seconds=setup_seconds, restore_seconds=restore_seconds,
                      instrumented_continuation_seconds=elapsed, continuation=loop,
                      setup_peak_allocated_bytes=setup_peak_allocated, setup_peak_reserved_bytes=setup_peak_reserved,
                      baseline_allocated_bytes=baseline_allocated, baseline_reserved_bytes=baseline_reserved,
                      gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      timing_scope='instrumented 100-step continuation; not full-fit prediction')
    except BaseException as exc:
        record.update(error=repr(exc), traceback=traceback.format_exc())
        try:
            if torch.cuda.is_initialized():
                record.update(failure_allocated_bytes=torch.cuda.memory_allocated(),
                              failure_reserved_bytes=torch.cuda.memory_reserved(),
                              failure_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        except Exception as memory_error:
            record['failure_memory_observation_error'] = repr(memory_error)
        raise
    finally:
        durable.write_once(output / 'receipt.json', record)
    return record
