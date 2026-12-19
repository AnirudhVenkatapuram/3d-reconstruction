from pathlib import Path
import copy
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from nerfstudio.engine.trainer import Trainer
from nerfstudio.pipelines.base_pipeline import VanillaPipeline
import nerfstudio.utils.eval_utils as ev
import synthetic_base as base
import teacher_restore as core
import eval_hook

class EvalPipeline(VanillaPipeline):
    def __init__(self, teacher):
        torch.nn.Module.__init__(self)
        self._model=base.Model(False); object.__setattr__(self,'teacher',teacher)
        def load():
            if self.teacher is None: raise RuntimeError('unexpected teacher construction')
            self._model._vggt=copy.deepcopy(self.teacher); return self._model._vggt
        self._model._maybe_load_vggt=load

class Config:
    def __init__(self,path,pipeline,step):
        self.method_name='dummy'; self.load_step=step; self.path=path
        self.pipeline=types.SimpleNamespace(datamanager=types.SimpleNamespace(_target=None),model=types.SimpleNamespace(),setup=lambda **kw:pipeline)
    def get_checkpoint_dir(self): return self.path

class EvalTests(unittest.TestCase):
    def fixture(self,path,teacher):
        torch.manual_seed(19)
        source=base.FakeTrainer(path,teacher)
        Trainer.save_checkpoint(source,123)
        teacher_copy=copy.deepcopy(source.pipeline.model._vggt) if teacher else None
        if teacher_copy is not None: teacher_copy.eval()
        return source,EvalPipeline(teacher_copy),path/'step-000000123.ckpt'
    def evaluate(self,root,pipeline,checkpoint,step=123,expect=123):
        config=Config(root,pipeline,step); cfgfile=root/'config.yml'; cfgfile.write_text('synthetic')
        registered=types.SimpleNamespace(pipeline=types.SimpleNamespace(datamanager=types.SimpleNamespace(_target=object)))
        with patch.object(ev,'TrainerConfig',Config),patch.object(ev.yaml,'load',return_value=config),patch.dict(ev.all_methods,{'dummy':registered}),patch.object(ev.torch.cuda,'is_available',return_value=False):
            with eval_hook._eval_hook(checkpoint,core.sha(checkpoint),expect,lambda t,m:None,expected_teacher=bool(pipeline.teacher)) as receipt:
                result=ev.eval_setup(cfgfile,test_mode='inference')
            return result,receipt
    def test_teacher_eval_setup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); src,pipeline,path=self.fixture(root,True)
            old=ev.eval_load_checkpoint
            (_,actual,_,step),receipt=self.evaluate(root,pipeline,path)
            self.assertIs(old,ev.eval_load_checkpoint);self.assertEqual(step,123)
            self.assertEqual(receipt[0]['teacher_keys'],2)
            self.assertTrue(core.equal(src.pipeline.state_dict(),actual.state_dict()))
    def test_teacher_free_eval_setup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src,pipeline,path=self.fixture(root,False)
            (_,actual,_,_),receipt=self.evaluate(root,pipeline,path)
            self.assertEqual(receipt[0]['teacher_keys'],0)
            self.assertTrue(core.equal(src.pipeline.state_dict(),actual.state_dict()))
    def test_wrong_step_refuses_before_load(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,pipeline,path=self.fixture(root,True);old=ev.eval_load_checkpoint
            with self.assertRaisesRegex(RuntimeError,'target/step mismatch'): self.evaluate(root,pipeline,path,step=122)
            self.assertIs(old,ev.eval_load_checkpoint);self.assertIsNone(pipeline.model._vggt)
    def test_mismatched_teacher_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,pipeline,path=self.fixture(root,True)
            with torch.no_grad(): pipeline.teacher.weight.add_(1)
            with self.assertRaisesRegex(RuntimeError,'teacher tensor mismatch'): self.evaluate(root,pipeline,path)
    def test_public_entry_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):eval_hook.setup()
if __name__=='__main__':unittest.main()
