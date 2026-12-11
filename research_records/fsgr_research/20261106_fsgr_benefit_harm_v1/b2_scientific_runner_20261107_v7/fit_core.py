"""Unreleased scientific schedule and arm selector."""
ARMS = ('N', 'Z', 'C00', 'C10', 'C01', 'C11')

def scope_for(arm, native_scope, feature_scope):
    if arm not in ARMS: raise ValueError('unsupported arm')
    return native_scope(arm) if arm in ('N', 'Z') else feature_scope(arm)

def run_schedule(trainer, native_iteration, before, after, boundary, *, start=1001, end=29999):
    if (start, end) != (1001, 29999): raise ValueError('fixed B2 schedule required')
    for step in range(start, end + 1):
        trainer.step = step
        with trainer.train_lock:
            trainer.pipeline.train()
            for callback in trainer.callbacks: callback.run_callback_at_location(step, before)
            if trainer.pipeline.model.step != step: raise RuntimeError('model step mismatch')
            native_iteration(trainer, step)
            for callback in trainer.callbacks: callback.run_callback_at_location(step, after)
            boundary(step)
    return end
