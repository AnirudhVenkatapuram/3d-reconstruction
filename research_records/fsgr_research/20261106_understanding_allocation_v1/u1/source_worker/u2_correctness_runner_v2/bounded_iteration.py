"""Unreleased bounded sequencing candidate; no public execution entrypoint."""
from dataclasses import dataclass

class Refused(RuntimeError): pass

@dataclass(frozen=True)
class Bounds:
    start_step: int
    count: int
    def __post_init__(self):
        if type(self.start_step) is not int or self.start_step < 0 or type(self.count) is not int or not 1 <= self.count <= 1:
            raise Refused('this candidate allows exactly one explicitly numbered step')

class CpuMockTrainer:
    def __init__(self, callbacks): self.callbacks = callbacks

class CorrectnessOnly:
    """Wrapper around existing paused instance, preserving exact type for guard scope.

    Internal loop is CPU-testable; public calls remain blocked. A future integration
    must prove original callable identity and trusted release before exposing it.
    """
    def __init__(self, trainer, bounds):
        if not isinstance(bounds, Bounds): raise Refused('immutable bounds required')
        self._trainer = trainer
        self._bounds = bounds
        self._used = False
    def train(self, *args, **kwargs): raise Refused('full fit forbidden')
    def run(self, *args, **kwargs): raise Refused('trusted release and live implementation unavailable')
    def _cpu_test_sequencing(self, original, scope, before, after, *, mode):
        if type(self._trainer) is not CpuMockTrainer: raise Refused('CPU mock trainer only')
        if mode != 'state_update_correctness': raise Refused('gradient-only and full-fit modes unavailable')
        if self._used: raise Refused('one-shot budget exhausted')
        self._used = True
        with scope:
            step = self._bounds.start_step
            for callback in list(self._trainer.callbacks): callback.run_callback_at_location(step, location=before)
            result = original(self._trainer, step)
            for callback in list(self._trainer.callbacks): callback.run_callback_at_location(step, location=after)
            return result
