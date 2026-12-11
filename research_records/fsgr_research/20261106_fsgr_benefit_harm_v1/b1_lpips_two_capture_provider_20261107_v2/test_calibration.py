import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
import torch
import calibration_candidate as c


class FeatureModel:
    def __init__(self):
        self.training=True
        self.config=NS(enable_perceptual_loss=True,beta=1e-5,perceptual_target_source='matched_gt',perceptual_every_n_steps=1)
        self._vggt=torch.nn.Linear(1,1).requires_grad_(False).eval()
    def get_gt_img(self,image):return image
    def composite_with_background(self,image,bg):return image
    def _downscale_if_required(self,mask):return mask
    def get_loss_dict(self,outputs,batch):
        rgb=outputs['rgb'];gt=batch['image']
        if 'mask' in batch:rgb=rgb*batch['mask'];gt=gt*batch['mask']
        return {'perceptual_vggt':1e-5*((rgb*2-gt)**2).mean()}


class MockLPIPS(torch.nn.Module):
    def forward(self,pred,gt,normalize=False):
        if normalize is not True:raise ValueError('normalization required')
        return ((pred-gt)**2).mean()


class CalibrationTest(unittest.TestCase):
    def test_actual_pinned_view_metadata_and_train_exclusion(self):
        views,locked=c.load_pinned_metadata()
        self.assertEqual({k:len(v['views']) for k,v in locked.items()},{'t02':8,'t04':8})
        self.assertEqual(sum(len(x['views']) for x in locked.values()),16)
        audit=__import__('json').loads(c.AUDIT_PATH.read_text())
        leaked=audit['scenes']['t02']['splits']['test'][0]
        views['captures']['t02']['views'][0]['path']=leaked
        with self.assertRaises(ValueError):c.validated_view_manifest(views,audit)

    def test_camera_batch_fitting_hash_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'image_1.png';p.write_bytes(b'fitting data')
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            lock={'views':{'images/image_1.png':digest},'training_names':['images/image_1.png']}
            camera=NS(metadata={'cam_idx':0});batch={'image_idx':0}
            self.assertEqual(c.verify_view_identity(camera,batch,[p],lock,'images/image_1.png'),0)
            with self.assertRaises(ValueError):c.verify_view_identity(camera,{'image_idx':1},[p],lock,'images/image_1.png')
            with self.assertRaises(ValueError):c.verify_view_identity(camera,batch,[p],lock,'images/heldout.png')
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):c.verify_view_identity(camera,batch,[p],lock,'images/image_1.png')

    def test_gradient_norms_use_actual_feature_and_unweighted_lpips(self):
        m=FeatureModel();net=MockLPIPS().eval()
        rgb=torch.full((2,2,3),.2,requires_grad=True);gt=torch.full((2,2,3),.5)
        mask=torch.ones((2,2,1));mask[0,0]=0
        out={'rgb':rgb,'background':torch.zeros(3)};batch={'image':gt,'mask':mask}
        result=c.measure_rgb_gradients(model=m,outputs=out,batch=batch,lpips_alex=net,state_digest=lambda:'a'*64)
        expected_vggt=abs(1e-5*2*(.4-.5)*2/12)*9**.5
        expected_lpips=abs(2*(.2-.5)/12)*9**.5
        self.assertAlmostEqual(result['beta_vggt_rgb_grad_norm'],expected_vggt,places=10)
        self.assertAlmostEqual(result['lpips_rgb_grad_norm'],expected_lpips,places=7)
        self.assertIsNone(rgb.grad)
        self.assertTrue(all(p.grad is None for p in m._vggt.parameters()))

    def test_zero_nonfinite_training_or_changed_state_rejected(self):
        m=FeatureModel();net=MockLPIPS().eval();rgb=torch.full((2,2,3),.2,requires_grad=True)
        out={'rgb':rgb,'background':torch.zeros(3)};gt=torch.full((2,2,3),.4)
        with self.assertRaisesRegex(ValueError,'zero or nonfinite'):
            c.measure_rgb_gradients(model=m,outputs=out,batch={'image':gt},lpips_alex=net,state_digest=lambda:'a'*64)
        m._vggt.train()
        with self.assertRaisesRegex(ValueError,'frozen eval'):
            c.measure_rgb_gradients(model=m,outputs=out,batch={'image':gt},lpips_alex=net,state_digest=lambda:'a'*64)
        m._vggt.eval();gt=torch.full((2,2,3),.5);states=iter(['a'*64,'b'*64])
        with self.assertRaisesRegex(RuntimeError,'changed the audited'):
            c.measure_rgb_gradients(model=m,outputs=out,batch={'image':gt},lpips_alex=net,state_digest=lambda:next(states))
        bad_rgb=torch.full((2,2,3),float('nan'),requires_grad=True)
        with self.assertRaisesRegex(ValueError,'shape or values invalid'):
            c.measure_rgb_gradients(model=m,outputs={'rgb':bad_rgb,'background':torch.zeros(3)},
                                    batch={'image':gt},lpips_alex=net,state_digest=lambda:'a'*64)

    def test_pinned_16_view_ratio_and_hard_block(self):
        views,_=c.load_pinned_metadata();rows=[]
        for cap,v in views['captures'].items():
            for x in v['views']:
                rows.append({'capture':cap,'path':x['path'],'seed':42,'checkpoint_step':1000,
                             'beta_vggt_rgb_grad_norm':2.,'lpips_rgb_grad_norm':4.})
        self.assertEqual(c.finalize(views,rows)['coefficient'],.5)
        rows[0]['lpips_rgb_grad_norm']=0
        with self.assertRaises(ValueError):c.finalize(views,rows)
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):c.collect()

    def test_missing_or_changed_launch_locks_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'lock.json'
            lock={'status':'FROZEN','phase':'B2_CORRECTNESS',
                'view_draft_sha256':c.VIEW_SHA,'discovery_audit_sha256':c.AUDIT_SHA,'evidence':{}}
            p.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError,'external launch lock'):
                c.verify_launch_locks(p,'0'*64)
            with self.assertRaisesRegex(ValueError,'locks missing'):
                c.verify_launch_locks(p,c.sha(p))
            docs={'master_b1_decision':{'phase':'B1','status':'PASS'},
                  'source_lock':{'status':'FROZEN','files':{}},
                  'data_lock':{'status':'FROZEN','view_draft_sha256':c.VIEW_SHA,'discovery_audit_sha256':c.AUDIT_SHA},
                  'prefix_lock':{'status':'FROZEN'},'metric_lock':{'status':'FROZEN'},'budget_lock':{'status':'FROZEN'}}
            for name,doc in docs.items():
                q=Path(tmp)/(name+'.json');q.write_text(json.dumps(doc))
                lock['evidence'][name]={'path':str(q),'sha256':c.sha(q)}
            p.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError,'lacks required component roles'):
                c.verify_launch_locks(p,c.sha(p))


if __name__=='__main__':unittest.main()
