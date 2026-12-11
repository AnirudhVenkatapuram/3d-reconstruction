"""CPU integration check of installed gsplat operations, not renderer/GPU."""
import unittest
import numpy as np
import torch
from gsplat.strategy.ops import duplicate,split,remove
from typed_counts import Event
from typed_lineage import post_growth,corresponding_prunes

class Tests(unittest.TestCase):
    def test_actual_duplicate_split_remove_order_and_optimizer_state(self):
        ids=['a','b','c','d','e'];event=Event(3000,5,1,2,2,6)
        cm=np.array([1,0,0,0,0],dtype=bool);sm=np.array([0,1,0,1,0],dtype=bool)
        slots=post_growth(event,ids,cm,sm)
        values={'means':torch.arange(15,dtype=torch.float32).reshape(5,3),'scales':torch.zeros(5,3),'quats':torch.tensor([[1.,0.,0.,0.]]*5),'opacities':torch.zeros(5,1)}
        params={k:torch.nn.Parameter(v) for k,v in values.items()};opts={k:torch.optim.Adam([p],lr=1e-3) for k,p in params.items()}
        for name,p in params.items():p.grad=torch.ones_like(p);opts[name].step();opts[name].zero_grad()
        state={'ancestry':torch.arange(5)}
        duplicate(params,opts,state,torch.tensor(cm));split(params,opts,state,torch.tensor(np.concatenate([sm,[False]])))
        self.assertEqual(len(params['means']),8)
        self.assertEqual(state['ancestry'].tolist(),[ids.index(x.parent) for x in slots])
        for k,p in params.items():
            self.assertIs(opts[k].param_groups[0]['params'][0],p);self.assertEqual(opts[k].state[p]['exp_avg'].shape,p.shape)
        common={x.slot for x in slots};score={k:0. for k in common};score['clone:0']=5.;score['split:0:0']=4.
        selected,masks=corresponding_prunes(event,{'a':slots,'b':slots},scores=score,forced={'a':set(),'b':set()})
        expected=[ids.index(x.parent) for x,m in zip(slots,masks['a']) if not m]
        remove(params,opts,state,torch.from_numpy(masks['a']))
        self.assertEqual(len(params['means']),event.after);self.assertEqual(state['ancestry'].tolist(),expected)
        for k,p in params.items():
            self.assertIs(opts[k].param_groups[0]['params'][0],p);self.assertEqual(opts[k].state[p]['exp_avg'].shape,p.shape)

class PairedActualOpsTests(unittest.TestCase):
    def test_different_parents_same_prune_slots_and_split_rng(self):
        ids=['a','b','c','d','e'];event=Event(3000,5,1,2,2,6)
        masks=[(np.array([1,0,0,0,0],bool),np.array([0,1,0,1,0],bool)),(np.array([0,0,1,0,0],bool),np.array([1,0,0,0,1],bool))]
        slotsets=[post_growth(event,ids,*pair) for pair in masks]
        common={x.slot for x in slotsets[0]}&{x.slot for x in slotsets[1]};scores={k:0. for k in common};scores['clone:0']=5.;scores['split:0:0']=4.
        selected,removal=corresponding_prunes(event,{'a':slotsets[0],'b':slotsets[1]},scores=scores,forced={'a':set(),'b':set()})
        rngs=[]
        for branch,(cm,sm),slots in zip(('a','b'),masks,slotsets):
            values={'means':torch.arange(15,dtype=torch.float32).reshape(5,3),'scales':torch.zeros(5,3),'quats':torch.tensor([[1.,0.,0.,0.]]*5),'opacities':torch.zeros(5,1)}
            params={k:torch.nn.Parameter(v) for k,v in values.items()};opts={k:torch.optim.Adam([p],lr=1e-3) for k,p in params.items()};state={'ancestry':torch.arange(5)}
            duplicate(params,opts,state,torch.from_numpy(cm));torch.manual_seed(123);split(params,opts,state,torch.from_numpy(np.concatenate([sm,[False]])));rngs.append(torch.get_rng_state().clone())
            self.assertEqual(state['ancestry'].tolist(),[ids.index(x.parent) for x in slots])
            expected=[ids.index(x.parent) for x,m in zip(slots,removal[branch]) if not m]
            remove(params,opts,state,torch.from_numpy(removal[branch]));self.assertEqual(state['ancestry'].tolist(),expected);self.assertEqual(len(params['means']),event.after)
        self.assertTrue(torch.equal(rngs[0],rngs[1]));self.assertEqual(selected,{'clone:0','split:0:0'})
