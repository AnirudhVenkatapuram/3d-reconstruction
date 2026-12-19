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
        trainer=Correct();strategy=Strategy();trainer.pipeline=types.SimpleNamespace(model=types.SimpleNamespace(strategy=strategy,info={}),train=lambda:None)
        class Callback:
            def run_callback_at_location(self,step,location):
                events.append(location)
                if location=='after':
                    import torch
                    t=torch.tensor(1.);t.absgrad=torch.tensor([7.]);trainer.pipeline.model.info['means2d']=t
                    strategy.step_post_backward(step=step,info=trainer.pipeline.model.info)
        trainer.callbacks=[Callback()]
        candidate=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='x',snapshot_sha='x',row={'arm':'N','task_id':'U2-t02-42-0-N'})
        @contextlib.contextmanager
        def scope(*a,**k):
            events.append('enter')
            try:yield
            finally:events.append('exit')
        kw=self.args();kw['require_feature_gradient']=False
        def capture(t,p,label,**kw):events.append(label);return label
        with patch.object(loop,'authorize_correctness'),patch.object(loop,'verify_snapshot'),patch.object(loop,'_require_setup'),patch.object(loop,'load_state_primitives'),patch.object(loop,'automatic_guarded_recording',scope),patch.object(loop,'capture_boundary',capture),patch.object(loop,'failure_sink',return_value=lambda exc:None):
            out=loop.run_correctness(candidate,trainer,loop.OneStep(1001),**kw)
        self.assertEqual(events,['enter','before','before_iteration','iteration','after_iteration','after','strategy','after_callbacks','exit'])
        self.assertEqual(out['adc_consumed']['absgrad'].item(),7.)
        self.assertEqual(out['feature_gradient'],'UNAVAILABLE')
    def test_feature_scope_success_is_collected(self):
        import types, contextlib
        events=[]
        class Strategy:
            def step_post_backward(self,**kwargs):events.append('strategy')
        class Base:
            def train_iteration(self,step):events.append('step');return ('loss','dict','metrics')
        class Paused(Base):pass
        class Correct(Paused):pass
        Paused._u2_correctness_class=Correct;Paused._u2_original_train_iteration=Base.train_iteration
        trainer=Correct();trainer._u2_adapter=object();strategy=Strategy();trainer.pipeline=types.SimpleNamespace(model=types.SimpleNamespace(strategy=strategy,info={}),train=lambda:None)
        class Callback:
            def run_callback_at_location(self,step,location):
                if location=='after':
                    import torch
                    t=torch.tensor(1.);t.absgrad=torch.tensor([7.]);trainer.pipeline.model.info['means2d']=t
                    strategy.step_post_backward(step=step,info=trainer.pipeline.model.info)
        trainer.callbacks=[Callback()]
        candidate=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='x',snapshot_sha='x',row={'arm':'F','task_id':'U2-t02-42-0-F'})
        @contextlib.contextmanager
        def feature_scope(*args):
            events.append('enter');yield types.SimpleNamespace(result={'observed':True});events.append('exit')
        kw=self.args();kw['require_feature_gradient']=True
        with patch.object(loop,'authorize_correctness'),patch.object(loop,'verify_snapshot'),patch.object(loop,'_require_setup'),patch.object(loop,'load_state_primitives'),patch.object(loop,'automatic_guarded_recording',return_value=contextlib.nullcontext()),patch.object(loop,'capture_boundary',return_value={}),patch.object(loop,'scoped_feature_probe',feature_scope),patch.object(loop,'failure_sink',return_value=lambda e:None):
            result=loop.run_correctness(candidate,trainer,loop.OneStep(1001),**kw)
        self.assertEqual(result['feature_gradient'],{'observed':True});self.assertEqual(events,['enter','step','exit','strategy'])
    def test_feature_scope_failure_marks_and_stops(self):
        import types, contextlib
        events=[]
        class Base:
            def train_iteration(self,step):events.append('step');raise ValueError('feature mismatch')
        class Paused(Base):pass
        class Correct(Paused):pass
        Paused._u2_correctness_class=Correct;Paused._u2_original_train_iteration=Base.train_iteration
        trainer=Correct();trainer._u2_adapter=object();trainer.callbacks=[];trainer.pipeline=__import__('types').SimpleNamespace(train=lambda:None)
        candidate=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='x',snapshot_sha='x',row={'arm':'F','task_id':'U2-t02-42-0-F'})
        @contextlib.contextmanager
        def scope(*args):
            events.append('feature-enter')
            try:yield types.SimpleNamespace(result=None)
            finally:events.append('feature-exit')
        kw=self.args();kw['require_feature_gradient']=True
        with patch.object(loop,'authorize_correctness'),patch.object(loop,'verify_snapshot'),patch.object(loop,'_require_setup'),patch.object(loop,'load_state_primitives'),patch.object(loop,'automatic_guarded_recording',return_value=contextlib.nullcontext()),patch.object(loop,'capture_boundary',return_value={}),patch.object(loop,'scoped_feature_probe',scope),patch.object(loop,'failure_sink',return_value=lambda e:events.append(type(e).__name__)):
            with self.assertRaisesRegex(ValueError,'feature mismatch'):loop.run_correctness(candidate,trainer,loop.OneStep(1001),**kw)
        self.assertEqual(events,['feature-enter','step','feature-exit','ValueError'])
        self.assertTrue(trainer._u2_probe_discarded)
    def test_bound(self):
        for n in (0,1002,True):
            with self.assertRaises(ValueError):loop.OneStep(n)

if __name__=='__main__':unittest.main()
