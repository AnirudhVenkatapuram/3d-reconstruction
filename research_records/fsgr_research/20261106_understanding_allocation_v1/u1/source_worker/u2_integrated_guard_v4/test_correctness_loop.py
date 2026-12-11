import contextlib
import types
import unittest
from unittest.mock import patch
import torch
import correctness_loop as loop
from worker_skeleton import NotReleased

class Tests(unittest.TestCase):
    def setUp(self):
        self.events=[]; events=self.events
        class Base:
            def train_iteration(self,step):events.append(('step',step));return 'result'
        class Paused(Base):
            def train_iteration(self,step):raise NotReleased()
        Paused.train_iteration.__u2_guard__='hard-stop-v1'
        class Correctness(Paused):
            def train(self):raise NotReleased()
        Paused._u2_correctness_class=Correctness
        Paused._u2_original_train_iteration=Base.train_iteration
        self.trainer=Correctness()
        class Callback:
            def run_callback_at_location(self,step,location):events.append((location,step))
        self.trainer.callbacks=[Callback()]
        self.trainer._u2_restored_receipt=dict(component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True)
        self.candidate=types.SimpleNamespace(trainer_class=Paused,row={'arm':'N'},snapshot_dir='snapshot',snapshot_sha='hash')
        a=torch.arange(15.).reshape(3,5)
        self.observations={'map':dict(aligned=a,shifted=torch.roll(a,(1,2),(0,1)),selected_aligned=torch.tensor([True,False]),selected_shifted=torch.tensor([False,True]))}
        self.kw=dict(release={},task_dir='task',owner_sha256='hash',slurm_id='1',callback_type=object,before_location='before',after_location='after',observations=self.observations)
    def test_release_gate_blocks_before_any_work(self):
        with self.assertRaises(NotReleased):loop.run_correctness(self.candidate,self.trainer,loop.OneStep(1001),**self.kw)
        self.assertEqual(self.events,[])
    def test_guarded_sequence_and_one_shot(self):
        events=self.events
        @contextlib.contextmanager
        def scope(*args,**kwargs):
            events.append('enter')
            try:yield
            finally:events.append('exit')
        with patch.object(loop,'authorize_correctness'),patch.object(loop,'verify_snapshot'),patch.object(loop,'automatic_guarded_recording',scope):
            result,checks=loop.run_correctness(self.candidate,self.trainer,loop.OneStep(1001),**self.kw)
            self.assertEqual(result,'result');self.assertTrue(checks['map']['half_shift'])
            self.assertEqual(events,['enter',('before',1001),('step',1001),('after',1001),'exit'])
            with self.assertRaises(NotReleased):loop.run_correctness(self.candidate,self.trainer,loop.OneStep(1001),**self.kw)
    def test_bad_diagnostic_closes_scope_and_consumes_allowance(self):
        @contextlib.contextmanager
        def scope(*args,**kwargs):
            try:yield
            finally:self.events.append('exit')
        self.observations['map']['shifted']=self.observations['map']['aligned']
        with patch.object(loop,'authorize_correctness'),patch.object(loop,'verify_snapshot'),patch.object(loop,'automatic_guarded_recording',scope):
            with self.assertRaises(loop.compare_map_probe.__globals__['DiagnosticFailure']):loop.run_correctness(self.candidate,self.trainer,loop.OneStep(1001),**self.kw)
            self.assertEqual(self.events[-1],'exit')
            with self.assertRaises(NotReleased):loop.run_correctness(self.candidate,self.trainer,loop.OneStep(1001),**self.kw)
    def test_reject_other_bounds(self):
        for n in (0,1002,30000,True):
            with self.assertRaises(ValueError):loop.OneStep(n)

if __name__=='__main__':unittest.main()
