import hashlib,tempfile,types,unittest
from pathlib import Path
import numpy as np
import torch
import frozen_topology_replay as tape_module
from guided_shadow import guided_growth_shadow,guided_shadow_scope

def duplicate(*,params,optimizers,state,mask):params['means']=torch.cat([params['means'],params['means'][mask]])
def inputs():
    strategy=types.SimpleNamespace(max_gaussians=0,saliency_lambda=.25,grow_grad2d=1.,grow_scale3d=.1,refine_scale2d_stop_iter=4000,grow_scale2d=.5)
    params={'means':torch.zeros(3,1),'scales':torch.log(torch.tensor([[.05],[.2],[.05]]))}
    state={'grad2d':torch.tensor([.9,.9,.1]),'count':torch.ones(3),'scene_scale':1.,'saliency_sum':torch.tensor([1.,1.,0.]),'saliency_count':torch.ones(3),'radii':torch.tensor([0.,0.,1.])}
    return strategy,params,state
class Tests(unittest.TestCase):
    def test_exact_guided_threshold_and_forced_screen(self):
        s,p,state=inputs();shadow=guided_growth_shadow(s,p,state,3000)
        np.testing.assert_array_equal(shadow['duplicate'],[True,False,False]);np.testing.assert_array_equal(shadow['split'],[False,True,True])
        s.max_gaussians=5
        with self.assertRaises(RuntimeError):guided_growth_shadow(s,p,state,3000)
    def test_recorder_keeps_shadow_mismatch_assertion(self):
        s,p,state=inputs();shadow=guided_growth_shadow(s,p,state,3000)
        with tempfile.TemporaryDirectory() as d:
            tape=tape_module.TopologyTape(Path(d)/'out');tape.begin(3000,'grow',3,shadow)
            with self.assertRaises(RuntimeError):tape.operation('duplicate',duplicate,params=p,optimizers={},state={},mask=torch.tensor([False,True,False]))
    def test_scope_rejects_changed_source_and_restores_original(self):
        s,p,state=inputs();model=types.SimpleNamespace(strategy=s);orig=tape_module.native_shadow
        digest=hashlib.sha256(Path(tape_module.__file__).read_bytes()).hexdigest()
        with self.assertRaises(RuntimeError):
            with guided_shadow_scope(tape_module,model,expected_module_sha256='0'*64):pass
        with guided_shadow_scope(tape_module,model,expected_module_sha256=digest):
            np.testing.assert_array_equal(tape_module.native_shadow(s,p,state,3000,'grow')['split'],[False,True,True])
            with self.assertRaises(RuntimeError):tape_module.native_shadow(object(),p,state,3000,'grow')
        self.assertIs(tape_module.native_shadow,orig)
