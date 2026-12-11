import hashlib,json,tempfile,types,unittest
from pathlib import Path
import numpy as np
import torch
from map_strategy_adapter import install_map_control

class Model:
    def __init__(self):
        self.training=True;self._last_stem='train';self.strategy=types.SimpleNamespace(absgrad=True);self.strategy_state={};self.info={}
        self.config=types.SimpleNamespace(enable_perceptual_loss=True,beta=1e-5,perceptual_target_source='matched_gt',vggt_checkpoint='teacher',feature_cache_dir='tokens')
    def get_outputs(self,camera):return {'rgb':torch.zeros(3,5,3),'background':torch.zeros(3)}
    def get_loss_dict(self,outputs,batch,metrics_dict=None):return {'main_loss':torch.tensor(1.)}
    def get_gt_img(self,image):return image
    def composite_with_background(self,image,background):return image

def setup(root):
    p=Path(root); a=np.arange(15,dtype=np.float32).reshape(3,5)/14
    np.savez_compressed(p/'train.npz',saliency=a)
    digest=hashlib.sha256((p/'train.npz').read_bytes()).hexdigest()
    (p/'provenance.json').write_text(json.dumps({'cache_sha256':{'train.npz':digest}}))
    return dict(attention_dir=p,provenance_sha=hashlib.sha256((p/'provenance.json').read_bytes()).hexdigest(),train_stems=['train'],teacher_checkpoint='teacher',feature_cache_dir='tokens')

class Tests(unittest.TestCase):
    def test_map_installs_after_restore_and_changes_only_map(self):
        with tempfile.TemporaryDirectory() as d:
            for arm in ['A','T','FA']:
                src=setup(d);m=Model();trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/training/train.png']))))
                r=install_map_control(trainer,arm,src,lambda camera:camera,lambda **kw:types.SimpleNamespace(**kw))
                out=m.get_outputs('train'); m.get_loss_dict(out,{'image':torch.ones(3,5,3),'image_idx':0})
                self.assertEqual(tuple(m.info['saliency_map'].shape),(3,5));self.assertFalse(m.info['saliency_map'].requires_grad)
                self.assertEqual(r['saliency_lambda'],.25)
                with self.assertRaises(RuntimeError):m.get_outputs('heldout')
    def test_eval_render_does_not_apply_map_or_call_training_resolver(self):
        with tempfile.TemporaryDirectory() as d:
            src=setup(d);m=Model();trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/training/train.png']))))
            install_map_control(trainer,'A',src,lambda camera: (_ for _ in ()).throw(AssertionError('resolver called')),lambda **kw:types.SimpleNamespace(**kw))
            m.training=False
            out=m.get_outputs('heldout')
            self.assertNotIn('saliency_map',m.info)
            with self.assertRaises(RuntimeError):m.get_loss_dict(out,{'image':torch.ones(3,5,3),'image_idx':0})
    def test_wrong_batch_and_fa_feature_stem_fail_before_loss(self):
        with tempfile.TemporaryDirectory() as d:
            src=setup(d);m=Model();trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/training/train.png']))))
            install_map_control(trainer,'FA',src,lambda c:c,lambda **kw:types.SimpleNamespace(**kw))
            out=m.get_outputs('train')
            with self.assertRaises(RuntimeError):m.get_loss_dict(out,{'image':torch.ones(3,5,3),'image_idx':1})
            m._last_stem='other'
            with self.assertRaises(RuntimeError):m.get_outputs('train')
    def test_changed_map_and_invalid_fa_fail(self):
        with tempfile.TemporaryDirectory() as d:
            src=setup(d);m=Model();trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/training/train.png']))))
            install_map_control(trainer,'T',src,lambda c:c,lambda **kw:types.SimpleNamespace(**kw))
            (Path(d)/'train.npz').write_bytes(b'tampered')
            out=m.get_outputs('train')
            with self.assertRaises(RuntimeError):m.get_loss_dict(out,{'image':torch.ones(3,5,3),'image_idx':0})
            m=Model();m.config.perceptual_target_source='cached';trainer.pipeline.model=m
            with self.assertRaises(RuntimeError):install_map_control(trainer,'FA',src,lambda c:c,lambda **kw:types.SimpleNamespace(**kw))
    def test_refuses_unexpected_existing_strategy_state(self):
        with tempfile.TemporaryDirectory() as d:
            src=setup(d);m=Model();m.strategy_state['saliency_sum']=None
            with self.assertRaises(RuntimeError):install_map_control(types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m,datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/training/train.png'])))),'A',src,lambda c:c,lambda **kw:types.SimpleNamespace(**kw))
