import inspect
import pathlib
import types
import unittest
from worker_skeleton import bind_paused_worker, NotReleased

class Model:
    def __init__(self):
        self.strategy=types.SimpleNamespace(absgrad=True,key_for_gradient='means2d')
        self.config=types.SimpleNamespace(enable_perceptual_loss=True,beta=1e-5)
    def get_loss_dict(self,outputs,batch,metrics_dict=None): return {}
    def step_post_backward(self,step): raise AssertionError('not run')
class Callback:
    def __init__(self,model):
        self.func=model.step_post_backward; self.where_to_run=['after']; self.args=[]; self.kwargs={}; self.iters=None; self.update_every_num_iters=None

def make_trainer():
    class Trainer:
        def setup(self):
            self.pipeline=types.SimpleNamespace(model=Model())
            self.callbacks=[Callback(self.pipeline.model)]
            self.gradient_accumulation_steps={'all':1}
            self.grad_scaler=types.SimpleNamespace(get_scale=lambda: 1.)
        def train_iteration(self,step): raise AssertionError('must not run')
    return Trainer

def receipt(trainer):
    return dict(checkpoint_sha256='a'*64,sidecar_sha256='b'*64,component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True)

class Tests(unittest.TestCase):
    def test_real_setup_order_and_permanent_train_stop(self):
        cls=make_trainer(); calls=[]
        def check(t):
            calls.append(len(t.callbacks)); return receipt(t)
        bind_paused_worker(cls,'F','after',check); trainer=cls(); trainer.setup()
        self.assertEqual(calls,[1]); self.assertTrue(trainer._u2_adapter.installed)
        self.assertEqual(inspect.signature(trainer.callbacks[0].func).parameters.keys(),{'step'})
        with self.assertRaises(NotReleased): trainer.train_iteration(1)
    def test_missing_or_invalid_receipt_fails_before_install(self):
        cls=make_trainer(); bind_paused_worker(cls,'R','after',lambda trainer: {'checkpoint_sha256':'bad'})
        trainer=cls()
        with self.assertRaises(RuntimeError): trainer.setup()
        self.assertFalse(hasattr(trainer,'_u2_adapter'))
    def test_prevent_duplicate_install(self):
        cls=make_trainer(); bind_paused_worker(cls,'S','after',receipt)
        with self.assertRaises(RuntimeError): bind_paused_worker(cls,'S','after',receipt)
    def test_installed_source_exposes_expected_points(self):
        root=pathlib.Path('/home/qzf7nj/.conda/envs/ns2/lib/python3.11/site-packages/nerfstudio/engine')
        text=(root/'trainer.py').read_text(); callbacks=(root/'callbacks.py').read_text()
        self.assertIn('self.callbacks = self.pipeline.get_training_callbacks(',text)
        self.assertIn('self.func = func',callbacks)
        self.assertIn('self.func(*self.args, **self.kwargs, step=step)',callbacks)

if __name__=='__main__': unittest.main()
