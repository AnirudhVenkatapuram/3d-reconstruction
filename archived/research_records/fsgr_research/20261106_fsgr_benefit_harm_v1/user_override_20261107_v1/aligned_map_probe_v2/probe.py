"""User-authorized t02 seed42 restored-state real-trainer diagnostic only."""
import hashlib, importlib.util, json, os, sys, time, traceback, types
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]
LEGACY=BASE.parent/'20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
sys.path.insert(0,str(LEGACY))
from campaign_worker import task_row,build,initialization_guard
from pinned_driver import validate_source_plan,load_runtime_dependencies
from real_prefix_restore import make_real_prefix_verifier
from audited_sources import load_audited_sources

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def emit(f,record):
 f.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def main(arm,out):
 import torch
 from nerfstudio.engine.trainer import Trainer
 from nerfstudio.engine.callbacks import TrainingCallbackLocation as Loc
 from nerfstudio.utils import writer
 if torch.cuda.get_device_name()!='NVIDIA RTX A6000': raise RuntimeError('actual RTX A6000 required')
 torch.set_num_threads(4)
 oldarm=arm if arm in ('N','Z') else 'F'
 row=task_row('t02',42,0,oldarm)
 config,_,build_receipt=build(row)
 source=validate_source_plan(row['source_plan'],row['source_plan_sha256'])
 deps=load_runtime_dependencies(source)
 from fsgr.research.paired_state import rng_state,restore_rng,state_digest
 config._target=Trainer;config.output_dir=out/'training'
 config.max_num_iterations=100
 config.steps_per_eval_batch=config.steps_per_eval_image=config.steps_per_eval_all_images=1000000000
 cfg=config.pipeline.model
 if oldarm=='F':
  cfg.enable_perceptual_loss=True;cfg.beta=1e-5;cfg.perceptual_target_source='matched_gt';cfg.perceptual_every_n_steps=1
  cfg.saliency_weighted_l1=False;cfg.densify_saliency_lambda=0.;cfg.max_gaussians=0
 trainer=config.setup(local_rank=0,world_size=1)
 init=[]
 with initialization_guard(build_receipt,deps.native_class,init.append):Trainer.setup(trainer,test_mode='test')
 verifier=make_real_prefix_verifier(row['prefixdir'],deps.primitives,expected_meta_sha256=row['prefix_metadata_sha256'])
 restored=verifier(trainer)
 model=trainer.pipeline.model
 st=model.strategy_state
 if any(st[k] is None or bool(torch.count_nonzero(st[k])) for k in ('grad2d','count')):raise RuntimeError('nonzero prefix ADC buffer')
 sources=load_audited_sources('t02')
 names=[Path(x).stem for x in trainer.pipeline.datamanager.train_dataset.image_filenames]
 if set(names)!=set(sources['train_stems']):raise RuntimeError('training images mismatch')
 emit(outlog,{'event':'RESTORED','arm':arm,'receipt':restored,'step':trainer.step,'grad2d_nonzero':0,'count_nonzero':0,'initialization':init})
 seen=set();cur={'step':None}; events=[]
 # Bind the historical map strategy only after verifying the common prefix.
 sys.path.insert(0,str(ROOT.parent/'controls_v2_historical_map'))
 from feature_steered_strategy import make_feature_steered_strategy
 from attention_priority import attention_error_priority
 import numpy as np
 model.strategy=make_feature_steered_strategy(**vars(model.strategy),saliency_lambda=.25,max_gaussians=0)
 model.strategy_state['saliency_sum']=None;model.strategy_state['saliency_count']=None
 original_map_loss=model.get_loss_dict
 def map_loss(_model,outputs,batch,metrics_dict=None):
  losses=original_map_loss(outputs,batch,metrics_dict)
  stem=cur.get('stem'); expected='image_000006'
  if stem!=expected:raise RuntimeError('unexpected first camera for source-pinned map')
  path=Path(sources['attention_dir'])/(stem+'.npz')
  expected_sha=(ROOT/'MAP_SHA256').read_text().split()[0]
  if sha(path)!=expected_sha:raise RuntimeError('attention guide hash mismatch')
  with np.load(path) as data:attention=torch.from_numpy(data['saliency'].astype(np.float32)).to(outputs['rgb'].device)
  gt=_model.composite_with_background(_model.get_gt_img(batch['image']),outputs['background']);rgb=outputs['rgb'].detach()
  if 'mask' in batch:
   mask=_model._downscale_if_required(batch['mask']).to(rgb);gt=gt*mask;rgb=rgb*mask
  priority,diag=attention_error_priority(attention,rgb,gt,mode='attention_error',patch_grid=(37,37))
  if priority.requires_grad or tuple(priority.shape)!=tuple(rgb.shape[:2]):raise RuntimeError('invalid priority')
  _model.info['saliency_map']=priority
  emit(outlog,{'event':'MAP_BOUND','step':cur['step'],'stem':stem,'guide_sha256':expected_sha,'diagnostics':diag,'strategy_source_sha256':sha(ROOT.parent/'controls_v2_historical_map/feature_steered_strategy.py')})
  return losses
 model.get_loss_dict=types.MethodType(map_loss,model)
 origout=model.get_outputs
 def get_outputs(camera):
  cur['stem']=names[int(camera.metadata['cam_idx'])]
  return origout(camera)
 model.get_outputs=get_outputs
 if oldarm=='F':
  origload=model._maybe_load_vggt
  def teacher(_model):
   if _model._vggt is not None:return origload()
   r=rng_state()
   try:return origload()
   finally:restore_rng(r)
  model._maybe_load_vggt=types.MethodType(teacher,model)
  origtokens=model._render_perceptual_tokens
  def tokens(_model,image):
   result=origtokens(image)
   if not torch.is_grad_enabled() and cur.get('stem') not in seen:
    guide=_model._last_guide
    cached=guide.tokens.to(result).reshape(-1,result.shape[-1]);live=result.detach().reshape(-1,result.shape[-1]);stem=cur['stem'];seen.add(stem)
    if cached.shape==live.shape:
     diff=(cached-live).abs(); record={'shapes_match':True,'max_abs':float(diff.max()),'mean_abs':float(diff.mean()),'rms_abs':float(diff.square().mean().sqrt()),'live_rms':float(live.square().mean().sqrt()),'allclose_fp16_1e-3':bool(torch.allclose(cached,live,atol=1e-3,rtol=1e-3))}
    else:record={'shapes_match':False,'cached_shape':list(cached.shape),'live_shape':list(live.shape)}
    emit(outlog,dict(event='MATCHED_GT_CACHE_COMPARISON',step=cur['step'],stem=stem,**record))
   return result
  model._render_perceptual_tokens=types.MethodType(tokens,model)
  control=ROOT.parent/'controls_v2_historical_map'
  sys.path.insert(0,str(control))
  for module in ('route_contract','route_adapter'):sys.modules.pop(module,None)
  import route_adapter
  origchoose=route_adapter.choose_route
  def choose(a,ps,cs,pa,ca,*,visible_mask):
   chosen=origchoose(a,ps,cs,pa,ca,visible_mask=visible_mask)
   p=torch.linalg.vector_norm(pa[visible_mask].double()); c=torch.linalg.vector_norm(ca[visible_mask].double()); selected=torch.linalg.vector_norm(chosen.adc_absgrad[visible_mask].double())
   cur['route']={'photo_abs_norm':float(p),'combined_abs_norm':float(c),'selected_abs_norm':float(selected),'alpha':chosen.magnitude_ratio,'feature_projected_signed_difference_norm':float(torch.linalg.vector_norm((cs-ps)[visible_mask].double()))}
   if a=='CS' and not torch.isclose(selected,c,atol=1e-7,rtol=1e-5):raise RuntimeError('CS absgrad norm mismatch')
   return chosen
  route_adapter.choose_route=choose
  adapter=route_adapter.CandidateRouteAdapter(trainer,arm,Loc.AFTER_TRAIN_ITERATION,atol=1e-6,rtol=1e-5).install()
 import gsplat.strategy.ops as ops
 import gsplat.strategy.default as default
 for name in ('duplicate','split','remove'):
  original=getattr(ops,name)
  def wrapped(*args,_name=name,_original=original,**kwargs):
   params=kwargs.get('params',args[0] if args else None);mask=kwargs.get('mask',args[3] if len(args)>3 else None)
   before=len(params['means']);n=int(mask.sum())
   if _name in ('duplicate','split') and before+n>5000000:raise RuntimeError('shared 5M resource guard')
   v=_original(*args,**kwargs);events.append({'operation':_name,'step':cur['step'],'before':before,'selected':n,'after':len(params['means'])});return v
  setattr(ops,name,wrapped);setattr(default,name,wrapped)
 for step in range(1001,1002):
  cur.update(step=step,route=None);trainer.step=step
  torch.cuda.synchronize();t=time.monotonic()
  with trainer.train_lock:
   trainer.pipeline.train()
   for cb in trainer.callbacks:cb.run_callback_at_location(step,Loc.BEFORE_TRAIN_ITERATION)
   loss,losses,metrics=Trainer.train_iteration(trainer,step)
   pre={'grad2d_sum':float(model.strategy_state['grad2d'].sum()),'count_sum':float(model.strategy_state['count'].sum())}
   for cb in trainer.callbacks:cb.run_callback_at_location(step,Loc.AFTER_TRAIN_ITERATION)
  torch.cuda.synchronize();duration=time.monotonic()-t
  sal=model.strategy_state.get('saliency_sum'); cnt=model.strategy_state.get('saliency_count')
  if sal is None or cnt is None or not bool((cnt>0).any()) or not bool((sal>0).any()):raise RuntimeError('map not accumulated on visible gaussians')
  emit(outlog,{'event':'MAP_ACCUMULATED','step':step,'visible_observations':float(cnt.sum()),'saliency_sum':float(sal.sum())})
  rec={'event':'STEP','step':step,'stem':cur.get('stem'),'elapsed_seconds':duration,'loss':float(loss.detach()),'population':int(model.num_points),'before_callback':pre,'after_callback':{'grad2d_sum':float(model.strategy_state['grad2d'].sum()),'count_sum':float(model.strategy_state['count'].sum())},'route':cur.get('route')}
  if step==1001:rec['parameters_sha256']=state_digest(model.gauss_params.state_dict())
  emit(outlog,rec)
 emit(outlog,{'event':'END','status':'COMPLETE_DIAGNOSTIC','arm':arm,'cache_stems_compared':len(seen),'operations':events,'post_adc_runtime_measured':False})

if __name__=='__main__':
 arm=sys.argv[1]; assert arm == 'C10'
 out=ROOT/'runs'/arm;out.mkdir(parents=True,exist_ok=False)
 with (out/'events.jsonl').open('x') as outlog:
  emit(outlog,{'event':'START','arm':arm,'job_id':os.environ.get('SLURM_JOB_ID'),'array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID'),'smoke_sha256':sha(__file__),'control_sha256':sha(ROOT.parent/'controls_v2_historical_map/route_contract.py')})
  try:main(arm,out)
  except BaseException as e:
   emit(outlog,{'event':'FAIL','error':repr(e),'traceback':traceback.format_exc()});raise
