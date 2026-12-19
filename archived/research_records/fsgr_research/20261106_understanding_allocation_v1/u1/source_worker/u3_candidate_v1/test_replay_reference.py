import tempfile,unittest
from pathlib import Path
import torch
from frozen_topology_replay import TopologyTape

def duplicate(*,params,optimizers,state,mask):
    params['means']=torch.cat((params['means'],params['means'][mask]))

class Tests(unittest.TestCase):
    def test_recorded_mask_replayed_across_feature_states(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);record=TopologyTape(root/'record');p={'means':torch.tensor([1.,2.])}
            record.begin(1100,'grow',2);record.operation('duplicate',duplicate,params=p,optimizers={},state={},mask=torch.tensor([True,False]));record.end((1,0),3);record.finish()
            for i,feature in enumerate([False,True]):
                replay=TopologyTape(root/f'replay{i}',root/'record')
                q={'means':torch.tensor([1.,2.],requires_grad=True)}
                loss=(q['means']**2).sum()+((q['means']**3).sum() if feature else 0.)
                grad,=torch.autograd.grad(loss,q['means'])
                replay.begin(1100,'grow',2)
                replay.operation('duplicate',duplicate,params=q,optimizers={},state={},mask=torch.tensor([False,True]))
                replay.end((1,0),3);replay.finish()
                self.assertEqual(float(q['means'][-1]),1.)
                if feature:self.assertFalse(torch.equal(grad,torch.tensor([2.,4.])))
