from contextlib import nullcontext
import threading
from types import SimpleNamespace
import unittest
from native_step import run_one


class Callback:
    def __init__(self, trainer, events): self.trainer, self.events = trainer, events
    def run_callback_at_location(self, step, location):
        self.events.append((location, step, self.trainer.step))
        if location == 'before': self.trainer.pipeline.model.step = step


class Test(unittest.TestCase):
    def fixture(self):
        events = []; model = SimpleNamespace(step=1000)
        def train(): events.append(('train_mode', trainer.step))
        trainer = SimpleNamespace(step=1000, train_lock=threading.RLock(), pipeline=SimpleNamespace(model=model, train=train), callbacks=[])
        trainer.callbacks = [Callback(trainer, events)]
        return trainer, events
    def test_native_order_and_result_check(self):
        trainer, events = self.fixture()
        def iteration(t, step):
            events.append(('iteration', t.step, t.pipeline.model.step)); return 'result'
        def check(result): events.append(('check', result))
        result, observed = run_one(trainer, step=1001, before='before', after='after', iteration=iteration,
                                   observer=lambda: nullcontext('observation'), result_check=check)
        self.assertEqual((result, observed), ('result', 'observation'))
        self.assertEqual(events, [('train_mode', 1001), ('before', 1001, 1001), ('iteration', 1001, 1001),
                                  ('check', 'result'), ('after', 1001, 1001)])
    def test_wrong_step_or_missing_before_fails(self):
        trainer, _ = self.fixture()
        with self.assertRaisesRegex(RuntimeError, 'prescribed'):
            run_one(trainer, step=1002, before='before', after='after', iteration=lambda *_: None, observer=lambda: nullcontext())
        trainer.callbacks = []
        with self.assertRaisesRegex(RuntimeError, 'before callbacks'):
            run_one(trainer, step=1001, before='before', after='after', iteration=lambda *_: None, observer=lambda: nullcontext())


if __name__ == '__main__': unittest.main()
