"""CPU operation-level test of the port and optimizer/state binding."""
import json
from pathlib import Path
import torch
from gsplat.strategy.ops import duplicate
from component import corrected_duplicate

params={k:torch.nn.Parameter(v) for k,v in {
 'means':torch.tensor([[0.,0.,0.],[1.,1.,1.]]),
 'opacities':torch.logit(torch.tensor([0.2,0.8])),
 'scales':torch.zeros(2,3), 'quats':torch.tensor([[1.,0,0,0],[1.,0,0,0]])}.items()}
optimizers={k:torch.optim.Adam([v],lr=.01) for k,v in params.items()}
for k,v in params.items(): v.grad=torch.ones_like(v);optimizers[k].step();optimizers[k].zero_grad()
state={'grad2d':torch.tensor([1.,2.]),'count':torch.tensor([3.,4.]),'scene_scale':1.}
before=params['opacities'].sigmoid().clone();rng=torch.get_rng_state().clone()
n=corrected_duplicate(duplicate,params=params,optimizers=optimizers,state=state,mask=torch.tensor([True,False]))
assert n==1 and len(params['means'])==3
assert torch.equal(torch.get_rng_state(),rng)
after=params['opacities'].sigmoid()
assert torch.allclose(1-(1-after[0])*(1-after[2]),before[0],atol=2e-7)
assert after[1]==before[1] and after[0]==after[2]
for k,v in params.items():
 assert optimizers[k].param_groups[0]['params'][0] is v
 assert optimizers[k].state[v]['exp_avg'].shape==v.shape
assert state['grad2d'].tolist()==[1.,2.,1.]
result={'status':'PASS','clone_center_weight_preserved':True,'unselected_opacity_unchanged':True,
 'optimizer_bindings_and_moment_shapes':True,'state_extension':True,'rng_unchanged':True,
 'scope':'CPU operation test only; no renderer/trainer/quality claim'}
(Path(__file__).parent/'CPU_COMPONENT_CHECK.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
