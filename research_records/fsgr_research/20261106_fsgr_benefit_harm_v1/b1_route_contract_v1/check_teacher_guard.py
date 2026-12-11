import types,unittest
import torch
from teacher_data_guard import install_teacher_data_guard

def rng():return torch.get_rng_state().clone()
def restore(s):torch.set_rng_state(s)
def digest(s):return bytes(s.tolist())
class Model:
    def __init__(self):
        self.config=types.SimpleNamespace(enable_perceptual_loss=True,beta=1e-5,perceptual_target_source='matched_gt',perceptual_token_layer=-1,perceptual_render_size=518,perceptual_every_n_steps=1,vggt_checkpoint='teacher',feature_cache_dir='cache')
        self.training=True;self._last_stem='a';self._last_guide=types.SimpleNamespace(tokens=torch.ones(1));self._vggt=None
    def _maybe_load_vggt(self):
        if self._vggt is None:
            self._vggt=torch.nn.Linear(3,3);self._vggt.requires_grad_(False);self._vggt.eval()
        return self._vggt
    def _render_perceptual_tokens(self,image):return self._maybe_load_vggt()(image)
    def get_loss_dict(self,outputs,batch,metrics_dict=None):
        with torch.no_grad():target=self._render_perceptual_tokens(batch['image'].detach())
        pred=self._render_perceptual_tokens(outputs['rgb']);return {'perceptual_vggt':((pred-target)**2).mean()}
    def get_gt_img(self,x):return x
    def composite_with_background(self,x,b):return x

def case():
    model=Model();trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/training/a.png']))))
    sources=dict(train_stems=['a'],teacher_checkpoint='teacher',feature_cache_dir='cache')
    install_teacher_data_guard(trainer,'C10',sources,rng_state=rng,restore_rng=restore,state_digest=digest)
    return model
class Tests(unittest.TestCase):
    def test_lazy_teacher_rng_frozen_and_matched_gt(self):
        m=case();batch={'image':torch.ones(2,2,3),'image_idx':0};out={'rgb':torch.zeros(2,2,3,requires_grad=True),'background':torch.zeros(3)}
        before=rng();v=m.get_loss_dict(out,batch);self.assertTrue(torch.equal(before,rng()));self.assertTrue(v['perceptual_vggt'].requires_grad)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in m._vggt.parameters()))
    def test_missing_guide_or_wrong_context_fails(self):
        m=case();m._last_stem='heldout'
        with self.assertRaises(RuntimeError):m.get_loss_dict({'rgb':torch.zeros(2,2,3,requires_grad=True),'background':torch.zeros(3)},{'image':torch.ones(2,2,3)})
    def test_heldout_loss_fails_before_teacher(self):
        for eval_mode in (False,True):
            m=case();m.training=not eval_mode
            if not eval_mode:m._last_stem='heldout'
            with self.assertRaises(RuntimeError):m.get_loss_dict({'rgb':torch.zeros(2,2,3,requires_grad=True),'background':torch.zeros(3)},{'image':torch.ones(2,2,3)})
            self.assertIsNone(m._vggt)
    def test_wrong_batch_index_rejected_before_teacher(self):
        for index in (1, None, -1, True):
            m=case()
            with self.assertRaises(RuntimeError):m.get_loss_dict({'rgb':torch.zeros(2,2,3,requires_grad=True),'background':torch.zeros(3)},{'image':torch.ones(2,2,3),'image_idx':index})
            self.assertIsNone(m._vggt)
    def test_reject_wrong_split_and_teacher_config(self):
        model=Model();trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/heldout/z.png']))))
        with self.assertRaises(RuntimeError):install_teacher_data_guard(trainer,'C10',dict(train_stems=['a'],teacher_checkpoint='teacher',feature_cache_dir='cache'),rng_state=rng,restore_rng=restore,state_digest=digest)
    def test_reject_preloaded_teacher(self):
        model=Model();model._vggt=torch.nn.Linear(3,3)
        trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/training/a.png']))))
        with self.assertRaisesRegex(RuntimeError, 'preloaded teacher'):
            install_teacher_data_guard(trainer,'C10',dict(train_stems=['a'],teacher_checkpoint='teacher',feature_cache_dir='cache'),rng_state=rng,restore_rng=restore,state_digest=digest)
