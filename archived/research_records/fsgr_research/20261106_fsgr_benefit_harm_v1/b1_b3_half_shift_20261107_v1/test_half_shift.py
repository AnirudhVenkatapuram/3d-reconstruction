import hashlib
import importlib.util
from pathlib import Path
import tempfile
import types
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from half_shift_binding import TrainMapBinding
from map_training import install_map_training

SOURCE = Path(__file__).resolve().parents[4]/'github/jhapl-nerf/fsgr/fsgr/research/attention_priority.py'
spec=importlib.util.spec_from_file_location('priority_half_shift_test',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
priority_fn=module.attention_error_priority
POLICY='full_frame_resize_bilinear_align_corners_false'


class BindingTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'a.npz'
        self.array=np.array([[0.,.2,.3],[.4,.7,1.]],dtype='float32')
        np.savez_compressed(self.path,aligned=self.array,shifted=np.roll(self.array,1,0))
        self.entries={'a':{'path':str(self.path),'sha256':hashlib.sha256(self.path.read_bytes()).hexdigest()}}
        self.binding=TrainMapBinding(['a'],self.entries,spatial_policy=POLICY)

    def get(self, condition, hw=(4,5), **extra):
        args=dict(camera_index=0,batch_index=0,model_stem='a',render_hw=hw,
                  condition=condition,device='cpu',geometry_verified=True)
        args.update(extra)
        return self.binding.get_map(**args)

    def test_even_and_odd_final_pixels_shift_after_resize(self):
        for hw in ((4,6),(5,7),(1,5)):
            aligned=self.get('aligned',hw);shifted=self.get('shifted',hw)
            expected=F.interpolate(torch.from_numpy(self.array)[None,None],size=hw,
                                   mode='bilinear',align_corners=False)[0,0]
            self.assertTrue(torch.equal(aligned,expected))
            self.assertTrue(torch.equal(shifted,torch.roll(expected,(hw[0]//2,hw[1]//2),(0,1))))
            self.assertTrue(torch.equal(torch.sort(aligned.flatten()).values,torch.sort(shifted.flatten()).values))
            self.assertFalse(torch.equal(aligned,shifted))

    def test_no_or_wrong_geometry_fails_closed(self):
        with self.assertRaises(ValueError): self.get('aligned',geometry_verified=False)
        with self.assertRaises(ValueError): self.get('aligned',geometry_verified=1)
        with self.assertRaises(ValueError):
            TrainMapBinding(['a'],self.entries,spatial_policy='unknown_crop')
        with self.assertRaises(ValueError): self.get('shifted',(1,1))
        with self.assertRaises(ValueError): self.get('aligned',camera_index=1)
        with self.assertRaises(ValueError): self.get('aligned',model_stem='heldout')

    def test_unchanged_map_and_mutation_rejected(self):
        np.savez_compressed(self.path,aligned=np.zeros((3,3)),shifted=np.zeros((3,3)))
        with self.assertRaises(ValueError): TrainMapBinding(['a'],self.entries,spatial_policy=POLICY)
        self.entries['a']['sha256']=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.binding=TrainMapBinding(['a'],self.entries,spatial_policy=POLICY)
        with self.assertRaises(ValueError): self.get('shifted')

    def test_shift_precedes_current_error_priority(self):
        class Model:
            def __init__(self):
                self.training=True;self._last_stem='a';self.info={};self.step=1
                self.pred=torch.zeros((5,7,3),requires_grad=True)
            def get_outputs(self,camera):return {'rgb':self.pred,'background':torch.zeros(3)}
            def get_loss_dict(self,outputs,batch,metrics_dict=None):return {'main':outputs['rgb'].sum()}
            def get_gt_img(self,image):return image
            def composite_with_background(self,image,bg):return image
            def _downscale_if_required(self,mask):return mask
        model=Model();state,uninstall=install_map_training(model,self.binding,'shifted',priority_fn,
            geometry_guard=lambda *_:True,strategy_guard=lambda *_:True)
        camera=types.SimpleNamespace(metadata={'cam_idx':0})
        gt=torch.linspace(0,1,35).reshape(5,7,1).repeat(1,1,3)
        out=model.get_outputs(camera);model.get_loss_dict(out,{'image_idx':0,'image':gt})
        shifted=self.get('shifted',(5,7));expected,_=priority_fn(shifted,model.pred,gt,mode='attention_error',patch_grid=(37,37))
        self.assertTrue(torch.equal(model.info['saliency_map'],expected))
        aligned=self.get('aligned',(5,7));wrong,_=priority_fn(aligned,model.pred,gt,mode='attention_error',patch_grid=(37,37))
        self.assertFalse(torch.equal(wrong,expected))
        self.assertFalse(expected.requires_grad);self.assertEqual(state['priority_steps'],1)
        uninstall()


if __name__=='__main__':unittest.main()
