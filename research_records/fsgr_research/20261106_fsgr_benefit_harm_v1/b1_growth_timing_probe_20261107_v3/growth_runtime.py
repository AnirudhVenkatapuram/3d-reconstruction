"""Bounded timing mechanics, no release, no job submission, no metrics.

The caller must install actual restore, fitting-only teacher/route and 5M guards
before running. This module observes a prescribed native strategy callback,
which can legitimately select zero parents; it never repeats based on quality.
"""
from contextlib import contextmanager
import math
import time
import types
import torch

START, END, EVENT = 1001, 1100, 1100


def validate_schedule(strategy):
    keys = ('refine_start_iter', 'refine_stop_iter', 'refine_every', 'reset_every', 'pause_refine_after_reset')
    values = [getattr(strategy, key, None) for key in keys]
    if any(type(value) is not int for value in values): raise RuntimeError('actual strategy schedule missing')
    start, stop, every, reset, pause = values
    if every <= 0 or reset <= 0 or pause < 0: raise RuntimeError('invalid native refinement schedule')
    eligible = [step for step in range(START, END+1) if step > start and step < stop and step % every == 0 and step % reset >= pause]
    if eligible != [EVENT]: raise RuntimeError('actual schedule does not contain exactly the prescribed callback')
    return dict(zip(keys, values))


@contextmanager
def witness_growth(model):
    """Observe actual `_grow_gs`; zero selected is valid and reported."""
    strategy = model.strategy; original = strategy._grow_gs
    had_own = '_grow_gs' in vars(strategy); old = vars(strategy).get('_grow_gs'); observed = []
    def wrapped(*args, **kwargs):
        step = kwargs.get('step', args[3] if len(args) == 4 else None)
        if step != EVENT or observed: raise RuntimeError('unexpected or repeated growth callback')
        before = len(model.gauss_params['means'])
        result = original(*args, **kwargs)
        if not isinstance(result, tuple) or len(result) != 2 or any(type(v) is not int or v < 0 for v in result):
            raise RuntimeError('unexpected native growth result')
        after = len(model.gauss_params['means'])
        if after != before + result[0] + result[1]: raise RuntimeError('growth population semantics differ')
        observed.append({'step': step, 'before': before, 'after_growth_before_pruning': after,
                         'duplicated_parents': result[0], 'split_parents': result[1],
                         'selected_any': bool(result[0] or result[1])})
        return result
    strategy._grow_gs = wrapped
    try:
        yield observed
        if len(observed) != 1: raise RuntimeError('prescribed growth callback was not observed')
    finally:
        if had_own: strategy._grow_gs = old
        elif '_grow_gs' in vars(strategy): del strategy._grow_gs


@contextmanager
def count_teacher_forwards(model):
    """Count calls to GT and rendered teacher paths, not loss values."""
    original = model._render_perceptual_tokens
    had_own = '_render_perceptual_tokens' in vars(model); old = vars(model).get('_render_perceptual_tokens')
    counts = {'training_target': 0, 'rendered_prediction': 0}
    def wrapped(_model, image):
        if not torch.is_grad_enabled(): key = 'training_target'
        elif getattr(image, 'requires_grad', False): key = 'rendered_prediction'
        else: raise RuntimeError('teacher input is neither no-grad target nor live render')
        result = original(image); counts[key] += 1
        return result
    model._render_perceptual_tokens = types.MethodType(wrapped, model)
    try:
        yield counts
        if counts != {'training_target': END-START+1, 'rendered_prediction': END-START+1}:
            raise RuntimeError('live target/render teacher call count differs from frozen recipe')
    finally:
        if had_own: model._render_perceptual_tokens = old
        elif '_render_perceptual_tokens' in vars(model): delattr(model, '_render_perceptual_tokens')


def run_loop(trainer, *, before_location, after_location, run_iteration,
             synchronize, first_observer, event_sink, clock=time.monotonic):
    """Exactly 100 iterations, no evaluation/checkpoint, returns timing/counts.

    `first_observer` must be a context-manager factory that captures the
    predeclared first-step gradient/ADC controls. CPU tests may inject fakes.
    """
    model = trainer.pipeline.model
    schedule = validate_schedule(model.strategy)
    times, first = [], None
    with count_teacher_forwards(model) as counts, witness_growth(model) as growth:
        for step in range(START, END+1):
            synchronize(); started = clock()
            prior_counts = dict(counts)
            trainer.step = step
            with trainer.train_lock:
                trainer.pipeline.train()
                for cb in trainer.callbacks: cb.run_callback_at_location(step, location=before_location)
                if model.step != step: raise RuntimeError('before callbacks did not bind native model step')
                if step == START:
                    with first_observer() as observed:
                        run_iteration(trainer, step)
                        for cb in trainer.callbacks: cb.run_callback_at_location(step, location=after_location)
                    first = observed
                else:
                    run_iteration(trainer, step)
                    for cb in trainer.callbacks: cb.run_callback_at_location(step, location=after_location)
            synchronize(); duration = clock() - started
            if not math.isfinite(duration) or duration < 0: raise RuntimeError('invalid step timing')
            if any(counts[key] - prior_counts[key] != 1 for key in counts):
                raise RuntimeError('each step must run one target and one render teacher forward')
            row = {'step': step, 'seconds': duration, 'population_after_callback': len(model.gauss_params['means']),
                   'feature_training_steps_completed': len(times)+1, 'teacher_forward_counts': dict(counts)}
            event_sink(row)
            times.append(row)
        return {'schedule': schedule, 'step_timings': times, 'feature_training_steps_completed': len(times),
                'teacher_forward_counts': dict(counts),
                'growth': growth, 'first_observations': first,
                'timing_scope': 'per-step seconds include synchronizations/guards but exclude each subsequent durable write; total continuation includes writes; not full-fit prediction'}
