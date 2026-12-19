"""Bounded native step order, not a full Trainer.train implementation."""


def run_one(trainer, *, step, before, after, iteration, observer, result_check=None):
    if step != 1001: raise RuntimeError('only prescribed restored step 1001 is allowed')
    trainer.step = step
    with trainer.train_lock:
        trainer.pipeline.train()
        for callback in trainer.callbacks: callback.run_callback_at_location(step, location=before)
        if trainer.pipeline.model.step != step:
            raise RuntimeError('before callbacks did not bind native model step')
        with observer() as observed:
            result = iteration(trainer, step)
            if result_check is not None: result_check(result)
            for callback in trainer.callbacks: callback.run_callback_at_location(step, location=after)
    return result, observed
