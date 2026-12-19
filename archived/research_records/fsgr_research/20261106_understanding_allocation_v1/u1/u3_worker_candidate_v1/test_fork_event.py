import copy,unittest,types
import numpy as np
import torch
import fork_event as f
from u3_worker import verify_sources
class Tests(unittest.TestCase):
 def setUp(self):
  controls,replay=verify_sources();self.controls=controls;self.Event=__import__('typed_counts').Event
  from gsplat.strategy.default import DefaultStrategy
  vals={'means':torch.arange(15,dtype=torch.float32).reshape(5,3),'scales':torch.zeros(5,3),'quats':torch.tensor([[1.,0.,0.,0.]]*5),'opacities':torch.zeros(5,1)}
  params={k:torch.nn.Parameter(v) for k,v in vals.items()};self.opts={k:torch.optim.Adam([v],lr=.001) for k,v in params.items()}
  for k,p in params.items():p.grad=torch.ones_like(p);self.opts[k].step();self.opts[k].zero_grad()
  self.model=types.SimpleNamespace(step=3000,strategy=DefaultStrategy(),gauss_params=params,strategy_state={'scene_scale':1.,'ancestry':torch.arange(5)})
  self.event=self.Event(3000,5,1,2,2,6);self.ids=['a','b','c','d','e']
  self.cm=np.array([1,0,0,0,0],bool);self.sm=np.array([0,1,0,1,0],bool)
  self.rng=__import__('guarded_topology_replay').rng_signature()
 def call(self,**overrides):
  args=dict(event=self.event,base_ids=self.ids,clone_mask=self.cm,split_mask=self.sm,prune_slots={'clone:0','split:0:0'},expected_rng_before=self.rng);args.update(overrides)
  return f._apply_verified_event(self.model,self.opts,**args)
 def test_real_gsplat_mutation_and_optimizer_rebinding(self):
  result=self.call();self.assertEqual(result['after'],6);self.assertEqual(len(self.model.gauss_params['means']),6)
  self.assertEqual(len(result['persistent_lineages']),6)
  for k,p in self.model.gauss_params.items():self.assertIs(self.opts[k].param_groups[0]['params'][0],p);self.assertEqual(self.opts[k].state[p]['exp_avg'].shape,p.shape)
 def test_wrong_rng_or_illegal_mask_rejected_before_mutation(self):
  with self.assertRaises(f.Refused):self.call(expected_rng_before={'bad':'rng'})
  self.assertEqual(len(self.model.gauss_params['means']),5)
  with self.assertRaises(ValueError):self.call(split_mask=self.cm)
  self.assertEqual(len(self.model.gauss_params['means']),5)
 def test_mandatory_pruning_fails_closed(self):
  self.model.gauss_params['opacities'].data.fill_(-100)
  with self.assertRaises(f.Refused):self.call()
 def test_five_branch_common_prune_and_no_original_mutation(self):
  before={k:p.detach().clone() for k,p in self.model.gauss_params.items()};rng=torch.get_rng_state().clone()
  ce=np.array([1,0,1,0,1],bool);se=~ce
  scores={'gradient':[5,5,4,4,3],'aligned':[1,1,5,5,3],'shifted':[1,5,2,1,5]}
  plan=f._prepare_common_prunes(self.model,self.opts,event=self.event,base_ids=self.ids,clone_eligible=ce,split_eligible=se,forced_splits=np.zeros(5,dtype=bool),scores=scores,random_seed=7,prune_seed=9)
  self.assertEqual(len(plan['prune_slots']),2);self.assertEqual(len(plan['selection']),5)
  self.assertEqual(len({str(x) for x in plan['post_split_rng'].values()}),1)
  self.assertTrue(torch.equal(torch.get_rng_state(),rng))
  for k,p in self.model.gauss_params.items():torch.testing.assert_close(p,before[k]);self.assertIs(self.opts[k].param_groups[0]['params'][0],p)
  for arm,masks in plan['selection'].items():
   self.assertEqual((int(masks['clone'].sum()),int(masks['split'].sum())),(1,2))
   self.assertEqual(int(plan['removal_masks'][arm].sum()),2)
 def test_prepared_five_branches_execute_actual_fixed_events(self):
  ce=np.array([1,0,1,0,1],bool);se=~ce
  scores={'gradient':[5,5,4,4,3],'aligned':[1,1,5,5,3],'shifted':[1,5,2,1,5]}
  plan=f._prepare_common_prunes(self.model,self.opts,event=self.event,base_ids=self.ids,clone_eligible=ce,split_eligible=se,forced_splits=np.zeros(5,dtype=bool),scores=scores,random_seed=7,prune_seed=9)
  cpu_rng=torch.get_rng_state().clone();results=[]
  for masks in plan['selection'].values():
   params,opts,state=copy.deepcopy((self.model.gauss_params,self.opts,self.model.strategy_state))
   model=types.SimpleNamespace(step=3000,strategy=self.model.strategy,gauss_params=params,strategy_state=state)
   torch.set_rng_state(cpu_rng);expected=__import__('guarded_topology_replay').rng_signature()
   results.append(f._apply_verified_event(model,opts,event=self.event,base_ids=self.ids,clone_mask=masks['clone'],split_mask=masks['split'],prune_slots=plan['prune_slots'],expected_rng_before=expected))
  self.assertTrue(all((x['clone_count'],x['split_count'],x['removal_count'],x['after'])==(1,2,2,6) for x in results))
  self.assertEqual(len({str(x['rng_after']) for x in results}),1)
 def test_common_prune_shortage_fails_before_original_mutation(self):
  self.model.gauss_params['opacities'].data.fill_(-100)
  ce=np.array([1,0,1,0,1],bool);se=~ce
  scores={'gradient':[5,5,4,4,3],'aligned':[1,1,5,5,3],'shifted':[1,5,2,1,5]}
  with self.assertRaises(ValueError):f._prepare_common_prunes(self.model,self.opts,event=self.event,base_ids=self.ids,clone_eligible=ce,split_eligible=se,forced_splits=np.zeros(5,dtype=bool),scores=scores,random_seed=7,prune_seed=9)
  self.assertEqual(len(self.model.gauss_params['means']),5)
 def test_exact_500_steps_callback_order_and_topology_lock(self):
  model=self.model;model.step=3200
  seen=[]
  class Pipeline:
   def __init__(self,m):self.model=m
   def train(self):pass
  class Callback:
   def run_callback_at_location(self,step,location):
    if location=='before':model.step=step
    else:
     seen.append(step)
     if step%100==0:
      self.assert_zero(model.strategy._grow_gs(None,None,None,step),(0,0))
      self.assert_zero(model.strategy._prune_gs(None,None,None,step),0)
   @staticmethod
   def assert_zero(actual,expected):
    if actual!=expected:raise AssertionError('topology not frozen')
  trainer=types.SimpleNamespace(step=3200,pipeline=Pipeline(model),callbacks=[Callback()])
  def iteration(t,step):return torch.tensor(1.),{},{}
  result=f._continue_500(trainer,3200,original_iteration=iteration,before_location='before',after_location='after',deadline=1,monotonic=lambda:0.)
  self.assertEqual(result['optimizer_steps'],500);self.assertEqual(trainer.step,3700);self.assertEqual(len(seen),500)
  self.assertNotIn('_grow_gs',vars(model.strategy));self.assertEqual(len(model.gauss_params['means']),5)
 def test_topology_lock_rejects_direct_growth_and_restores_aliases(self):
  import gsplat.strategy.ops as ops
  model=self.model;model.step=3200;original=ops.duplicate
  class Pipeline:
   def __init__(self,m):self.model=m
   def train(self):pass
  class Callback:
   def run_callback_at_location(self,step,location):
    if location=='before':model.step=step
  trainer=types.SimpleNamespace(step=3200,pipeline=Pipeline(model),callbacks=[Callback()])
  def iteration(t,step):ops.duplicate();return torch.tensor(1.),{},{}
  with self.assertRaises(f.Refused):f._continue_500(trainer,3200,original_iteration=iteration,before_location='before',after_location='after',deadline=1,monotonic=lambda:0.)
  self.assertIs(ops.duplicate,original);self.assertNotIn('_grow_gs',vars(model.strategy))
 def test_public_path_unreleased(self):
  with self.assertRaises(f.Refused):f.apply_event()
if __name__=='__main__':unittest.main()
