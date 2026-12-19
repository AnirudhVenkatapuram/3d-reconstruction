from contextlib import contextmanager
from pathlib import Path
import types
import unittest
from unittest.mock import patch
import two_capture as provider

class Model: pass
class Trainer: pass
class Tensor:
    def to(self,device):return self
class Camera:
    def __init__(self):self.metadata={}
    def __getitem__(self,index):return Camera()
    def to(self,device):return self
class DM:pass

class TwoCapture(unittest.TestCase):
    def fixture(self):
        scenes={cap:{'views':{f'images/{cap}_{i}.png':'x' for i in range(8)}} for cap in ('t02','t04')}
        specs={cap:{'capture':cap,'seed':42,'step':1000,'checkpoint_sha256':cap+'c','sidecar_sha256':cap+'s'} for cap in scenes}
        return scenes,{'capture_order':['t02','t04'],'captures':specs}
    def test_all_16_ordered_views_after_complete_prefix_and_guard(self):
        scenes,spec=self.fixture();calls=[]
        def build(cap,s):
            t=Trainer();t._start_step=1001;t.pipeline=types.SimpleNamespace(model=Model())
            def verify(trainer):calls.append((cap,'verify'));return {'checkpoint_sha256':s['checkpoint_sha256'],'sidecar_sha256':s['sidecar_sha256'],'component_digests_verified':True,'first_rgb_verified':True,'first_photo_loss_verified':True}
            return {'trainer':t,'expected_trainer_class':Trainer,'expected_model_class':Model,'prefix_verifier':verify,'dispose':lambda:calls.append((cap,'dispose'))}
        @contextmanager
        def scope(cap,t,b,r):calls.append((cap,'enter'));yield;calls.append((cap,'exit'))
        def select(t,scene,view,*,bundle):calls.append(('select',view));return 'camera','batch','names'
        def measure(t,c,b,n,s,v,l,d):calls.append(('measure',v));return {'beta_vggt_rgb_grad_norm':1.,'lpips_rgb_grad_norm':2.}
        def finalize(rows):return rows
        rows=provider._collect_core(spec,scenes,build_capture=build,scope_factory=scope,lpips=None,state_digest=lambda c,t:lambda:'x',select_view=select,measure_view=measure,finalize=finalize)
        self.assertEqual(len(rows),16);self.assertEqual([r['capture'] for r in rows],['t02']*8+['t04']*8)
        self.assertTrue(all(r['seed']==42 and r['checkpoint_step']==1000 and 'path' in r for r in rows))
        self.assertEqual(calls[:4],[('t02','verify'),('t02','enter'),('select','images/t02_0.png'),('measure','images/t02_0.png')])
        self.assertIn(('t02','dispose'),calls);self.assertIn(('t04','dispose'),calls)
    def test_bad_prefix_never_enters_scope_and_disposes(self):
        scenes,spec=self.fixture();calls=[]
        def build(cap,s):
            t=Trainer();t._start_step=1001;t.pipeline=types.SimpleNamespace(model=Model())
            return {'trainer':t,'expected_trainer_class':Trainer,'expected_model_class':Model,'prefix_verifier':lambda t:{},'dispose':lambda:calls.append('dispose')}
        with self.assertRaisesRegex(RuntimeError,'prefix bytes differ'):
            provider._collect_core(spec,scenes,build_capture=build,scope_factory=lambda *a:calls.append('scope'),lpips=None,state_digest=None,select_view=None,measure_view=None,finalize=None)
        self.assertEqual(calls,['dispose'])
    def test_selected_camera_from_training_inventory_no_queue_change(self):
        dm=DM();dm.train_dataset=types.SimpleNamespace(image_filenames=[Path('/x/one.png'),Path('/x/two.png')]);dm.cached_train=[{'image':Tensor(),'image_idx':0},{'image':Tensor(),'image_idx':1}]
        dm.train_cameras=Camera();dm.device='cpu';dm.train_unseen_cameras=[1,0]
        t=Trainer();t.pipeline=types.SimpleNamespace(datamanager=dm)
        with patch.object(provider.calibration,'verify_view_identity') as verify:
            camera,batch,names=provider._select_train_view(t,{'views':{'images/two.png':'x'}},'images/two.png',expected_datamanager_class=DM)
        self.assertEqual(camera.metadata['cam_idx'],1);self.assertEqual(batch['image_idx'],1);self.assertEqual(dm.train_unseen_cameras,[1,0]);verify.assert_called_once()
    def test_order_seed_and_public_block(self):
        scenes,spec=self.fixture();spec['capture_order'].reverse()
        with self.assertRaisesRegex(RuntimeError,'fixed capture order'):provider._collect_core(spec,scenes,build_capture=None,scope_factory=None,lpips=None,state_digest=None,select_view=None,measure_view=None,finalize=None)
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):provider.collect()

if __name__=='__main__':unittest.main()
