"""B3 map-on population resource abort, not an algorithmic count cap.

Source-pinned FeatureSteeredStrategy ONLY. The caller must also lock the trainer,
callbacks, model source and task/spec, provide durable sinks and ensure no other
thread mutates global gsplat functions. No training or launch entrypoint.
"""
from contextlib import contextmanager
import hashlib
import inspect
import importlib
from pathlib import Path
import re
import torch

LIMIT = 5_000_000
DEFAULT_SHA = '21e28f5c3782765a73388e5867078c0fc4f02f7f8eafd87c714f4535df8d8c63'
OPS_SHA = 'dd2d9b1c8ba5993115d23cc8d5e43153d03c4dcb5979297e2015eaae81b4828b'
FEATURE_SHA = '425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b'
TASK = re.compile(r'^B3_t0[24]_s(?:42|43)_r0_(?:C00|C10|C01|C11|CS)_(?:aligned|shifted)_splatfacto_vggt$')


class ResourceAbort(RuntimeError):
    def __init__(self, record):
        super().__init__('Gaussian population resource abort')
        self.record = record


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _abort(*, task_id, step, operation, before, selected, projected, sink):
    record = {'task_id': task_id, 'step': step, 'operation': operation,
              'before': before, 'selected': selected, 'projected': projected,
              'limit': LIMIT, 'status': 'RESOURCE_ABORT',
              'reason': 'population resource safeguard', 'algorithmic_count_cap': False}
    sink(record)  # A failure to persist the marker is itself a hard failure.
    raise ResourceAbort(record)


def check_population(params, *, task_id, step, sink):
    if not isinstance(task_id, str) or not TASK.fullmatch(task_id) or type(step) is not int or step < 0 or not callable(sink):
        raise ValueError('invalid B3 task, step or abort sink')
    if not hasattr(params, 'keys') or 'means' not in params:
        raise RuntimeError('missing Gaussian means')
    n = len(params['means'])
    for name in params.keys():
        value = params[name]
        if not isinstance(value, torch.Tensor) or value.ndim == 0 or len(value) != n:
            raise RuntimeError('Gaussian parameter population mismatch: ' + str(name))
    if n > LIMIT:
        _abort(task_id=task_id, step=step, operation='boundary', before=n, selected=0, projected=n, sink=sink)
    return n


@contextmanager
def guarded_callbacks(trainer, *, task_id, abort_sink, event_sink):
    """Guard real before/after callback boundaries and gsplat operations.

    Install before the B route adapter so its callback identity check remains
    valid. This scope adds callbacks adjacent to the native ADC callback; it
    does not replace that callback or alter masks, thresholds, or strategy.
    """
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L
    if not isinstance(task_id, str) or not TASK.fullmatch(task_id) or not callable(abort_sink) or not callable(event_sink):
        raise ValueError('invalid B3 task or sinks')
    if sha(ops.__file__) != OPS_SHA or sha(default.__file__) != DEFAULT_SHA:
        raise RuntimeError('unreviewed gsplat source; guard refused')
    model = trainer.pipeline.model
    cls = type(model.strategy)
    if cls.__name__ != 'FeatureSteeredStrategy' or cls.__bases__ != (default.DefaultStrategy,):
        raise RuntimeError('actual pinned FeatureSteeredStrategy is required')
    feature = importlib.import_module(cls.__module__)
    if sha(feature.__file__) != FEATURE_SHA:
        raise RuntimeError('unreviewed feature strategy source; guard refused')
    factory = getattr(feature, 'make_feature_steered_strategy', None)
    if not callable(factory) or Path(inspect.getsourcefile(factory)).resolve() != Path(feature.__file__).resolve():
        raise RuntimeError('feature strategy factory is not source-backed')
    reference_cls = type(factory())
    if reference_cls.__bases__ != (default.DefaultStrategy,):
        raise RuntimeError('feature strategy reference has unexpected base')
    if getattr(model.strategy, 'saliency_lambda', None) != .25:
        raise RuntimeError('map-on saliency coefficient must equal .25')
    if getattr(model.strategy, 'max_gaussians', None) != 0:
        raise RuntimeError('strategy algorithmic max_gaussians must be off')
    if getattr(getattr(model, 'config', None), 'max_gaussians', 0) != 0:
        raise RuntimeError('algorithmic max_gaussians must be off')
    for name in ('step_post_backward', '_update_state', '_grow_gs', '_prune_gs'):
        if name in vars(model.strategy):
            raise RuntimeError('unexpected instance strategy override: ' + name)
        method = inspect.unwrap(getattr(type(model.strategy), name))
        source_module = default if name == '_prune_gs' else feature
        reference_method = inspect.unwrap(getattr(reference_cls, name))
        if (getattr(method, '__globals__', None) is not vars(source_module) or
            Path(inspect.getsourcefile(method)).resolve() != Path(source_module.__file__).resolve() or
            method.__code__ is not reference_method.__code__):
            raise RuntimeError('unexpected class strategy override: ' + name)
    callbacks = trainer.callbacks
    found = [cb for cb in callbacks if getattr(cb.func, '__self__', None) is model
             and getattr(cb.func, '__func__', None) is getattr(model.step_post_backward, '__func__', None)]
    if len(found) != 1:
        raise RuntimeError('unique native model ADC callback required')
    target = found[0]
    if target.where_to_run != [L.AFTER_TRAIN_ITERATION] or target.args or target.kwargs or target.iters is not None or target.update_every_num_iters not in (None, 1):
        raise RuntimeError('unexpected native ADC callback schedule')
    originals = {}
    for name in ('duplicate', 'split', 'remove'):
        op = getattr(ops, name, None)
        if not callable(op) or getattr(default, name, None) is not op or getattr(op, '_b2_resource_guard', False) or getattr(op, '_b3_resource_guard', False):
            raise RuntimeError('unverified or nested gsplat alias: ' + name)
        originals[name] = op

    def wrap(name, original):
        def guarded(*args, **kwargs):
            if args:
                raise RuntimeError('positional topology operation not audited')
            params, mask, step = kwargs.get('params'), kwargs.get('mask'), model.step
            before = check_population(params, task_id=task_id, step=step, sink=abort_sink)
            means = params['means']
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 1 or len(mask) != before or mask.device != means.device:
                raise RuntimeError('topology operation mask disagrees with live population')
            selected = int(mask.sum().item())
            projected = before + (selected if name in ('duplicate', 'split') else -selected)
            if projected < 0:
                raise RuntimeError('negative projected population')
            event = {'task_id': task_id, 'step': step, 'operation': name, 'before': before,
                     'selected': selected, 'projected': projected, 'algorithmic_count_cap': False}
            if projected > LIMIT:
                _abort(task_id=task_id, step=step, operation=name, before=before,
                       selected=selected, projected=projected, sink=abort_sink)
            event_sink(dict(event, status='BEFORE_OPERATION'))
            result = original(**kwargs)
            actual = check_population(params, task_id=task_id, step=step, sink=abort_sink)
            if actual != projected:
                raise RuntimeError('topology population semantics differ from audited source')
            event_sink(dict(event, status='AFTER_OPERATION', actual=actual))
            return result
        guarded._b3_resource_guard = True
        return guarded

    wrappers = {name: wrap(name, original) for name, original in originals.items()}
    def boundary(label, step):
        count = check_population(model.gauss_params, task_id=task_id, step=step, sink=abort_sink)
        event_sink({'task_id': task_id, 'step': step, 'operation': label, 'actual': count, 'status': 'BOUNDARY'})
    before_iteration = TrainingCallback([L.BEFORE_TRAIN_ITERATION], lambda step: boundary('before_iteration', step))
    before_adc = TrainingCallback([L.AFTER_TRAIN_ITERATION], lambda step: boundary('before_adc', step))
    after_adc = TrainingCallback([L.AFTER_TRAIN_ITERATION], lambda step: boundary('after_adc', step))
    for name, wrapper in wrappers.items():
        setattr(ops, name, wrapper)
        setattr(default, name, wrapper)
    callbacks.insert(0, before_iteration)
    target_index = callbacks.index(target)
    callbacks.insert(target_index, before_adc)
    callbacks.insert(target_index + 2, after_adc)
    try:
        yield
    finally:
        for cb in (before_iteration, before_adc, after_adc):
            if cb in callbacks:
                callbacks.remove(cb)
        for name, original in originals.items():
            setattr(ops, name, original)
            setattr(default, name, original)
