import contextlib
import subprocess
import sys
import types
import unittest
from unittest.mock import patch
import fit_core
import checkpoint_policy
import heldout_eval
import release_gate

class Callback:
    def __init__(self, t, records): self.t, self.records = t, records
    def run_callback_at_location(self, step, location):
        self.records.append((step, location, self.t.step))
        if location == 'before': self.t.pipeline.model.step = step

class FitTests(unittest.TestCase):
    def test_full_schedule_and_callback_order(self):
        records = []
        p = types.SimpleNamespace(model=types.SimpleNamespace(step=None), train=lambda: None)
        t = types.SimpleNamespace(step=None, pipeline=p, train_lock=contextlib.nullcontext())
        t.callbacks = [Callback(t, records)]
        steps = []
        def iteration(trainer, step):
            self.assertEqual(trainer.step, step)
            self.assertEqual(trainer.pipeline.model.step, step)
            steps.append(step)
        self.assertEqual(fit_core.run_schedule(t, iteration, 'before', 'after', lambda step: None), 29999)
        self.assertEqual(steps, list(range(1001, 30000)))
        self.assertEqual(records[:2], [(1001, 'before', 1001), (1001, 'after', 1001)])
        self.assertEqual(records[-2:], [(29999, 'before', 29999), (29999, 'after', 29999)])
    def test_bad_schedule_refused(self):
        with self.assertRaises(ValueError): fit_core.run_schedule(None, None, None, None, None, end=2)
    def test_bad_model_step_refused(self):
        p = types.SimpleNamespace(model=types.SimpleNamespace(step=-1), train=lambda: None)
        t = types.SimpleNamespace(pipeline=p, train_lock=contextlib.nullcontext(), callbacks=[])
        with self.assertRaises(RuntimeError): fit_core.run_schedule(t, None, None, None, lambda s: None)
    def test_all_routes(self):
        self.assertEqual([fit_core.scope_for(a, lambda x: ('native', x), lambda x: ('feature', x)) for a in fit_core.ARMS], [('native', 'N'), ('native', 'Z')] + [('feature', a) for a in ('C00','C10','C01','C11')])
        with self.assertRaises(ValueError): fit_core.scope_for('CS', None, None)
    def test_all_release_barriers_fail(self):
        with self.assertRaises(RuntimeError): release_gate.check('missing', 'missing')
        with self.assertRaises(RuntimeError): checkpoint_policy.preflight()
        with self.assertRaises(RuntimeError): heldout_eval.preflight()
        with patch.object(checkpoint_policy, 'CHECKPOINT_IMPLEMENTATION_READY', True):
            with self.assertRaises(RuntimeError): checkpoint_policy.preflight()
        with patch.object(heldout_eval, 'EVALUATION_IMPLEMENTATION_READY', True):
            with self.assertRaises(RuntimeError): heldout_eval.preflight()
    def test_entry_refuses(self):
        run = subprocess.run([sys.executable, 'child_entry.py', '--receipt', 'missing', '--spec', 'missing', '--provider', 'missing', '--output', 'missing', '--preflight-receipt', str(__import__('tempfile').mkdtemp() + '/preflight.json')], capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('NOT RELEASED', run.stderr)

if __name__ == '__main__': unittest.main()
