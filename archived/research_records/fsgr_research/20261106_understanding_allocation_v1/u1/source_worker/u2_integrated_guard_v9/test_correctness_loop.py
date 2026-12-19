import inspect
import unittest
from unittest.mock import patch
import correctness_loop as loop
from worker_skeleton import NotReleased

class Tests(unittest.TestCase):
    def args(self):
        return dict(release={},task_dir='task',owner_sha256='hash',slurm_id='1',callback_type=object,before_location='before',after_location='after',state_source_sha256='a'*64,require_feature_gradient=True)
    def test_gate_and_no_fabricated_observation_argument(self):
        self.assertNotIn('observations',inspect.signature(loop.run_correctness).parameters)
        with self.assertRaises(NotReleased):loop.run_correctness(None,None,loop.OneStep(1001),**self.args())
        with self.assertRaises(TypeError):loop.run_correctness(None,None,loop.OneStep(1001),observations={'fake':True},**self.args())
    def test_feature_check_never_silently_passes(self):
        # Direct source-level refusal, prior to any state-source loading or iteration.
        import types
        class Base:
            def train_iteration(self,step):pass
        class Paused(Base):pass
        class Correct(Paused):pass
        Paused._u2_correctness_class=Correct;Paused._u2_original_train_iteration=Base.train_iteration
        candidate=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='x',snapshot_sha='x')
        with patch.object(loop,'authorize_correctness'),patch.object(loop,'verify_snapshot'),patch.object(loop,'_require_setup'),patch.object(loop,'load_state_primitives') as loader:
            with self.assertRaisesRegex(NotReleased,'feature gradient'):loop.run_correctness(candidate,Correct(),loop.OneStep(1001),**self.args())
            loader.assert_not_called()
    def test_guarded_sequence_collects_directly(self):
        import types, contextlib
        events=[]
        class Strategy:
            def step_post_backward(self,**kwargs):events.append('strategy')
        class Base:
            def train_iteration(self,step):events.append('iteration');return ('loss','dict','metrics')
        class Paused(Base):pass
        class Correct(Paused):pass
        Paused._u2_correctness_class=Correct;Paused._u2_original_train_iteration=Base.train_iteration
        trainer=Correct();strategy=Strategy();trainer.pipeline=types.SimpleNamespace(model=types.SimpleNamespace(strategy=strategy,info={}))
        class Callback:
            def run_callback_at_location(self,step,location):
                events.append(location)
                if location=='after':
                    import torch
                    t=torch.tensor(1.);t.absgrad=torch.tensor([7.]);trainer.pipeline.model.info['means2d']=t
                    strategy.step_post_backward(step=step,info=trainer.pipeline.model.info)
        trainer.callbacks=[Callback()]
        candidate=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='x',snapshot_sha='x')
        @contextlib.contextmanager
        def scope(*a,**k):
            events.append('enter')
            try:yield
            finally:events.append('exit')
        kw=self.args();kw['require_feature_gradient']=False
        def capture(t,p,label,**kw):events.append(label);return label
        with patch.object(loop,'authorize_correctness'),patch.object(loop,'verify_snapshot'),patch.object(loop,'_require_setup'),patch.object(loop,'load_state_primitives'),patch.object(loop,'automatic_guarded_recording',scope),patch.object(loop,'capture_boundary',capture):
            out=loop.run_correctness(candidate,trainer,loop.OneStep(1001),**kw)
        self.assertEqual(events,['enter','before','before_iteration','iteration','after_iteration','after','strategy','after_callbacks','exit'])
        self.assertEqual(out['adc_consumed']['absgrad'].item(),7.)
        self.assertEqual(out['feature_gradient'],'UNAVAILABLE')
    def test_bound(self):
        for n in (0,1002,True):
            with self.assertRaises(ValueError):loop.OneStep(n)

if __name__=='__main__':unittest.main()
