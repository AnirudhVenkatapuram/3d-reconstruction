import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import eval_guard as guard

class Teacher(torch.nn.Module):
    def __init__(self):super().__init__();self.aggregator=torch.nn.Linear(2,2)
class CameraOpt:
    def apply_to_camera(self,c):return c
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.ones(1));self._vggt=Teacher();self.camera_optimizer=CameraOpt()
    def get_loss_dict(self,*args):return {}
    def _maybe_load_vggt(self):return self._vggt
    def _render_perceptual_tokens(self,*args):return None
    def _apply_bilateral_grid(self,*args):return None
    def get_outputs_for_camera(self,camera):return {'rgb':self.weight.clone()}
class Pipeline(torch.nn.Module):
    def __init__(self):super().__init__();self.model=Model()

def digest(value):return hashlib.sha256(repr(value).encode()).hexdigest()
class Tests(unittest.TestCase):
    def setup(self):
        p=Pipeline().eval().requires_grad_(False);teacher=p.model._vggt
        return p,teacher,lambda:digest(p.model.weight.detach().tolist()),lambda c:digest(c.position)
    def test_verified_restore_then_render_and_denials(self):
        p,t,state,cam=self.setup();verified=[];camera=SimpleNamespace(position=[1,2,3]);opt=torch.optim.SGD([torch.nn.Parameter(torch.ones(1))],lr=.1)
        with guard._eval_only(p,expected_model_class=Model,expected_teacher_class=Teacher,verified_teacher=lambda x:verified.append(x),state_digest=state,camera_digest=cam,optimizers=[opt]):
            self.assertEqual(p.model.get_outputs_for_camera(camera)['rgb'].item(),1)
            for call in (lambda:p.model.get_loss_dict(None,None),lambda:p.model._maybe_load_vggt(),lambda:t.aggregator(torch.ones(1,2)),lambda:p.model.camera_optimizer.apply_to_camera(camera),lambda:p.model._apply_bilateral_grid(),lambda:opt.step()):
                with self.assertRaisesRegex(RuntimeError,'forbids'):call()
        self.assertEqual(verified,[t]);self.assertIs(p.model._maybe_load_vggt(),t)
    def test_camera_and_model_mutation_detected(self):
        p,t,state,cam=self.setup();camera=SimpleNamespace(position=[1])
        p.model.get_outputs_for_camera=lambda c:(c.position.append(3) or {})
        with self.assertRaisesRegex(RuntimeError,'mutated camera'):
            with guard._eval_only(p,expected_model_class=Model,expected_teacher_class=Teacher,verified_teacher=lambda x:None,state_digest=state,camera_digest=cam):p.model.get_outputs_for_camera(camera)
    def test_unfrozen_wrong_class_and_setup_factor_refused(self):
        p,t,state,cam=self.setup();p.model.weight.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError,'not frozen'):
            with guard._eval_only(p,expected_model_class=Model,expected_teacher_class=Teacher,verified_teacher=lambda x:None,state_digest=state,camera_digest=cam):pass
        class Parser:pass
        parser=Parser();parser.downscale_factor=None;config=SimpleNamespace(pipeline=SimpleNamespace(datamanager=SimpleNamespace(dataparser=parser)))
        with self.assertRaisesRegex(RuntimeError,'explicit frozen'):guard.verify_setup_config(config,expected_parser_class=Parser,expected_downscale=1)
        parser.downscale_factor=1;self.assertEqual(guard.verify_setup_config(config,expected_parser_class=Parser,expected_downscale=1)['downscale_factor'],1)
    def test_hard_block(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):guard.run()
        with patch.object(guard,'EVAL_GUARD_READY',True):
            with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):guard.run()

if __name__=='__main__':unittest.main()
