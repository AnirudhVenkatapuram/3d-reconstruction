"""Synthetic CPU only: actual native save/load and vanilla pipeline semantics."""
import json
from pathlib import Path
import tempfile
import types
import unittest
import torch
from nerfstudio.engine.trainer import Trainer
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.pipelines.base_pipeline import VanillaPipeline

class Model(torch.nn.Module):
    def __init__(self, teacher=True):
        super().__init__()
        self.render = torch.nn.Linear(3, 2)
        self._vggt = torch.nn.Linear(3, 2) if teacher else None
        if teacher:
            for p in self._vggt.parameters(): p.requires_grad_(False)
        self.step = -1
    def update_to_step(self, step): self.step = step

class Pipeline(torch.nn.Module):
    def __init__(self, teacher=True): super().__init__(); self._model = Model(teacher)
    @property
    def model(self): return self._model
    load_pipeline = VanillaPipeline.load_pipeline

class Bundle:
    load_optimizers = Optimizers.load_optimizers
    load_schedulers = Optimizers.load_schedulers
    def __init__(self, model):
        optimizer = torch.optim.Adam(model.render.parameters(), lr=0.01)
        self.optimizers = {'fields':optimizer}
        self.schedulers = {'fields':torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.5)}

class FakeTrainer:
    def __init__(self, directory, teacher=True):
        self.pipeline=Pipeline(teacher); self.optimizers=Bundle(self.pipeline.model)
        self.grad_scaler=torch.amp.GradScaler('cpu')
        self.checkpoint_dir=directory
        self.config=types.SimpleNamespace(save_only_latest_checkpoint=True,load_dir=directory,load_checkpoint=None,load_step=123,load_scheduler=True)
        self._start_step = -1

def assert_nested(test, a, b):
    if isinstance(a, torch.Tensor): test.assertTrue(torch.equal(a,b)); return
    if isinstance(a, dict):
        test.assertEqual(set(a),set(b))
        for key in a: assert_nested(test,a[key],b[key])
    elif isinstance(a,(list,tuple)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):assert_nested(test,x,y)
    else: test.assertEqual(a,b)

class CheckpointRoundTrip(unittest.TestCase):
    def test_native_format_and_teacher_registered(self):
        torch.manual_seed(218)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); original=FakeTrainer(root)
            optimizer=original.optimizers.optimizers['fields']
            loss=original.pipeline.model.render(torch.ones(1,3)).sum()
            original.grad_scaler.scale(loss).backward()
            original.grad_scaler.step(optimizer); original.grad_scaler.update()
            original.optimizers.schedulers['fields'].step()
            self.assertTrue(original.optimizers.optimizers['fields'].state)
            self.assertTrue(original.grad_scaler.state_dict())
            Trainer.save_checkpoint(original,123)
            checkpoint=root/'step-000000123.ckpt'
            loaded=torch.load(checkpoint,map_location='cpu',weights_only=False)
            self.assertEqual(set(loaded),{'step','pipeline','optimizers','schedulers','scalers'})
            teacher_keys=sorted(k for k in loaded['pipeline'] if '._vggt.' in k)
            self.assertEqual(teacher_keys,['_model._vggt.bias','_model._vggt.weight'])
            restored=FakeTrainer(root)
            with torch.no_grad():
                for p in restored.pipeline.parameters(): p.zero_()
            Trainer._load_checkpoint(restored)
            self.assertEqual(restored._start_step,124)
            self.assertEqual(restored.pipeline.model.step,123)
            assert_nested(self,original.pipeline.state_dict(),restored.pipeline.state_dict())
            assert_nested(self,optimizer.state_dict(),restored.optimizers.optimizers['fields'].state_dict())
            assert_nested(self,original.optimizers.schedulers['fields'].state_dict(),restored.optimizers.schedulers['fields'].state_dict())
            assert_nested(self,original.grad_scaler.state_dict(),restored.grad_scaler.state_dict())
            self.assertTrue(all(not p.requires_grad for p in restored.pipeline.model._vggt.parameters()))
            missing=FakeTrainer(root,teacher=False)
            with self.assertRaises(RuntimeError): Trainer._load_checkpoint(missing)
            print('ROUNDTRIP_RESULT '+json.dumps({'synthetic_checkpoint_bytes':checkpoint.stat().st_size,'teacher_keys':teacher_keys,'step':123,'teacher_absent_load_refused':True},sort_keys=True))

if __name__=='__main__': unittest.main()
