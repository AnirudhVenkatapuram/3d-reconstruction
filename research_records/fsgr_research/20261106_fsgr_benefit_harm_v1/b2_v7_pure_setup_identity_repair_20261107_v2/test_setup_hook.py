"""Native Trainer.setup and _load_checkpoint with CPU synthetic components."""
import copy
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from nerfstudio.engine.trainer import Trainer
import nerfstudio.engine.trainer as native
import synthetic_base as base
import teacher_restore as core
import setup_hook as hook
import diagnostic_identity as identity
import fake_provider

class NativeSetup(unittest.TestCase):
    def fixture(self,root,step,teacher):
        torch.manual_seed(11)
        source=base.FakeTrainer(root,teacher=teacher)
        optim=source.optimizers.optimizers['fields']
        source.grad_scaler.scale(source.pipeline.model.render(torch.ones(1,3)).sum()).backward()
        source.grad_scaler.step(optim); source.grad_scaler.update(); source.optimizers.schedulers['fields'].step()
        teacher_copy=copy.deepcopy(source.pipeline.model._vggt) if teacher else None
        if teacher_copy is not None: teacher_copy.eval()
        Trainer.save_checkpoint(source,step)
        path=root/f'step-{step:09d}.ckpt'
        dest=base.FakeTrainer(root,teacher=False); dest.config.load_step=step
        cls=fake_provider.build_config(); t=cls.__new__(cls)
        t.pipeline=None; t.optimizers=None; t.grad_scaler=dest.grad_scaler
        t.device='cpu';t.world_size=1;t.local_rank=0;t.base_dir=root;t._start_step=0
        pipeline=dest.pipeline
        def maybe_load():
            if teacher_copy is None: raise RuntimeError('teacher should not load for prefix')
            pipeline.model._vggt=copy.deepcopy(teacher_copy)
            return pipeline.model._vggt
        pipeline.model._maybe_load_vggt=maybe_load
        pipeline.get_training_callbacks=lambda attrs:[]
        dest.config.pipeline=types.SimpleNamespace(setup=lambda **kwargs:pipeline)
        dest.config.viewer=types.SimpleNamespace(relative_log_filename='viewer.log')
        dest.config.logging=types.SimpleNamespace(relative_log_dir='log')
        for method in ('is_viewer_legacy_enabled','is_viewer_enabled','is_wandb_enabled','is_tensorboard_enabled','is_comet_enabled'):
            setattr(dest.config,method,lambda:False)
        dest.config.max_num_iterations=1;dest.config.experiment_name='x';dest.config.project_name='x'
        t.config=dest.config; t.setup_optimizers=lambda:dest.optimizers; t._check_viewer_warnings=lambda:None
        return source,t,path
    def runsetup(self,trainer,path,step,mode,attest=lambda t:None):
        with patch.object(native.writer,'setup_event_writer'),patch.object(native.writer,'setup_local_writer'),patch.object(native.writer,'put_config'),patch.object(native.profiler,'setup_profiler'),patch.object(native.dataclasses,'asdict',return_value={}):
            with patch.object(identity,'PROVIDER',Path(fake_provider.__file__).resolve()), patch.object(identity,'PROVIDER_SHA',core.sha(fake_provider.__file__)), hook._hook(trainer,path,core.sha(path),step,mode,attest) as receipt:
                Trainer.setup(trainer,test_mode='inference')
            return receipt
    def test_prefix_native_setup(self):
        with tempfile.TemporaryDirectory() as d:
            source,t,path=self.fixture(Path(d),1000,False)
            receipt=self.runsetup(t,path,1000,'training_prefix')
            self.assertEqual(receipt[0]['teacher_keys'],0);self.assertIsNone(t.pipeline.model._vggt)
            self.assertEqual(t._start_step,1001);self.assertNotIn('_load_checkpoint',vars(t))
            self.assertTrue(core.equal(source.pipeline.state_dict(),t.pipeline.state_dict()))
    def test_teacher_native_setup(self):
        with tempfile.TemporaryDirectory() as d:
            source,t,path=self.fixture(Path(d),123,True); attested=[]
            receipt=self.runsetup(t,path,123,'teacher_checkpoint',lambda teacher:attested.append(id(teacher)))
            self.assertEqual(receipt[0]['teacher_keys'],2); self.assertEqual(attested,[id(t.pipeline.model._vggt)])
            self.assertTrue(core.equal(source.pipeline.state_dict(),t.pipeline.state_dict()))
            self.assertTrue(core.equal(core._optimizer_state(source),core._optimizer_state(t)))
            self.assertNotIn('_load_checkpoint',vars(t))
    def test_wrong_mode_refuses_and_removes_hook(self):
        with tempfile.TemporaryDirectory() as d:
            _,t,path=self.fixture(Path(d),1000,True)
            with self.assertRaisesRegex(RuntimeError,'unexpectedly contains teacher'):
                self.runsetup(t,path,1000,'training_prefix')
            self.assertNotIn('_load_checkpoint',vars(t))
    def test_partial_teacher_refused_before_native_load(self):
        with tempfile.TemporaryDirectory() as d:
            _,t,path=self.fixture(Path(d),123,True)
            state=torch.load(path,map_location='cpu',weights_only=False)
            del state['pipeline']['_model._vggt.bias']; torch.save(state,path)
            with self.assertRaisesRegex(RuntimeError,'teacher key mismatch'):
                self.runsetup(t,path,123,'teacher_checkpoint')
            self.assertNotIn('_load_checkpoint',vars(t))
            self.assertEqual(t._start_step,0)
    def test_source_identity_rejects_modified_or_unpinned_class(self):
        cls=fake_provider.build_config()
        with patch.object(identity,'PROVIDER',Path(fake_provider.__file__).resolve()), patch.object(identity,'PROVIDER_SHA',core.sha(fake_provider.__file__)):
            identity.active_target_descriptor(cls)
            cls.train=lambda self:None
            with self.assertRaises(ValueError): identity.active_target_descriptor(cls)
        with self.assertRaises(ValueError): identity.active_target_descriptor(fake_provider.build_config())
    def test_release_block(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):hook.setup()
        with patch.object(hook,'HOOK_IMPLEMENTATION_READY',True):
            with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):hook.setup()
if __name__=='__main__':unittest.main()
