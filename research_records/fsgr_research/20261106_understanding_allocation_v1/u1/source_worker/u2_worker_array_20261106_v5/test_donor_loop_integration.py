"""CPU integration of bounded donor loop with real gsplat/tape operation path."""
import contextlib,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
import gsplat.strategy.default as default
sys.path.insert(0,'/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
from fsgr.feature_steered_strategy import make_feature_steered_strategy
import bounded_correctness as bounded
from composition import record_donor_with_guard
from refinement_schedule import FrozenSchedule

class Tests(unittest.TestCase):
 def run_donor(self,guided):
  params={k:torch.nn.Parameter(v) for k,v in {'means':torch.arange(9,dtype=torch.float32).reshape(3,3),'scales':torch.log(torch.tensor([[.05,.05,.05],[.2,.2,.2],[.05,.05,.05]])),'quats':torch.tensor([[1.,0.,0.,0.]]*3),'opacities':torch.zeros(3,1)}.items()}
  opts={k:torch.optim.Adam([v],lr=.001) for k,v in params.items()}
  knobs=dict(grow_grad2d=1.,grow_scale3d=.1,refine_scale2d_stop_iter=0,prune_opa=.01,reset_every=3000)
  strategy=make_feature_steered_strategy(**knobs,saliency_lambda=.25,max_gaussians=0) if guided else default.DefaultStrategy(**knobs)
  state={'grad2d':torch.tensor([.9,.9,.1] if guided else [1.1,.9,.1]),'count':torch.ones(3),'scene_scale':1.}
  if guided:state.update(saliency_sum=torch.tensor([1.,1.,0.]),saliency_count=torch.ones(3))
  arm='A' if guided else 'Z';task='U2-t02-42-0-'+arm
  model=types.SimpleNamespace(strategy=strategy,gauss_params=params,step=1000,training=False)
  class Base:
   def train_iteration(self,step):return None
  class Paused(Base):pass
  class Correct(Paused):pass
  Paused._u2_correctness_class=Correct;Paused._u2_original_train_iteration=Base.train_iteration
  trainer=Correct();trainer.pipeline=types.SimpleNamespace(model=model,train=lambda:setattr(model,'training',True))
  class Callback:
   def run_callback_at_location(self,step,location):
    model.step=step
    if location=='after' and step==1100:
     strategy._grow_gs(params,opts,state,step);strategy._prune_gs(params,opts,state,step)
  trainer.callbacks=[Callback()]
  candidate=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='s',snapshot_sha='h',row={'arm':arm,'task_id':task})
  with tempfile.TemporaryDirectory() as d:
   @contextlib.contextmanager
   def scope(*args,**kwargs):
    with record_donor_with_guard(model,task_id=task,donor_tape_dir=Path(d)/'tape',expected_strategy_class=type(strategy),abort_sink=lambda r:None) as tape:
     yield {'donor':True,'tape':tape}
   lineage=types.SimpleNamespace(boundary=lambda:None,pre_event=lambda p:{'lineage':'synthetic'},observation_scope=lambda obs:contextlib.nullcontext())
   with patch.object(bounded,'authorize_correctness'),patch.object(bounded,'load_state_primitives',return_value=types.SimpleNamespace(state_digest=lambda x:'d'*64)),patch.object(bounded,'capture_boundary',return_value={}),patch.object(bounded,'capture_adc_consumption',return_value=contextlib.nullcontext({'absgrad':'sample'})),patch.object(bounded,'verify_snapshot'),patch.object(bounded,'_require_setup'),patch.object(bounded,'failure_sink',return_value=lambda e:None),patch.object(bounded,'automatic_guarded_recording',scope),patch.object(bounded,'lineage_scope',return_value=contextlib.nullcontext(lineage)),patch.object(bounded,'observe_parents',return_value=contextlib.nullcontext({'fake':True})),patch.object(bounded,'canonical_masks',return_value={'clone':'mask','split':'mask'}),patch.object(bounded,'capture_internal',return_value=None):
    bounded.run(candidate,trainer,FrozenSchedule(1001,1100,1100),release=None,task_dir='x',owner_sha256='h',slurm_id='1',callback_type=object,before_location='before',after_location='after',require_feature_gradient=False)
   manifest=json.loads((Path(d)/'tape/manifest.json').read_text())
   self.assertEqual([x['phase'] for x in manifest['phases']],['grow','prune']);self.assertEqual(manifest['mode'],'adaptive_record')

 def test_z_donor_finishes_real_tape(self):self.run_donor(False)
 def test_a_donor_finishes_real_tape(self):self.run_donor(True)
