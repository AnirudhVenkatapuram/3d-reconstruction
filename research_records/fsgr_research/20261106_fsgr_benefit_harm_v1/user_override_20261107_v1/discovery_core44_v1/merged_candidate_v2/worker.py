"""Prospective merged trainer/evaluator. Full science deliberately blocked."""
import argparse,hashlib,json,math,os,sys,time,traceback,types
from pathlib import Path
R=Path(__file__).resolve().parent; D=R.parent; U=D.parent; BASE=U.parent
LEGACY=BASE.parent/'20261106_understanding_allocation_v1/u1/source_worker/u2_integrated_guard_v18'
sys.path.insert(0,str(LEGACY))
from campaign_worker import task_row,build,initialization_guard
from pinned_driver import validate_source_plan,load_runtime_dependencies
from real_prefix_restore import make_real_prefix_verifier
from audited_sources import load_audited_sources

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):
 with Path(path).open('x') as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def emit(f,rec):f.write(json.dumps(rec,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def spec(index):
 m=json.loads((D/'CORE_MATRIX.json').read_text());row=m['rows'][index]
 if row['index']!=index or len(m['rows'])!=44:raise RuntimeError('invalid manifest')
 for n,h in m['control_sha256'].items():
  if sha(Path(m['control_dir'])/n)!=h:raise RuntimeError('control identity changed')
 return row

def create(row,out,*,evaluation=False,checkpoint=None):
 import torch
 from nerfstudio.engine.trainer import Trainer
 if torch.cuda.get_device_name()!='NVIDIA RTX A6000':raise RuntimeError('unexpected GPU')
 torch.set_num_threads(4)
 arm=row['arm'];oldarm=arm if arm in ('N','Z') else 'F'
 oldrow=task_row(row['capture'],row['seed'],0,oldarm)
 config,_,receipt=build(oldrow)
 root=validate_source_plan(oldrow['source_plan'],oldrow['source_plan_sha256']);deps=load_runtime_dependencies(root)
 config._target=Trainer;config.output_dir=out/'nerfstudio';config.max_num_iterations=28999
 config.steps_per_eval_batch=config.steps_per_eval_image=config.steps_per_eval_all_images=1000000000
 modelconfig=config.pipeline.model
 if oldarm=='F':
  modelconfig.enable_perceptual_loss=True;modelconfig.beta=1e-5;modelconfig.perceptual_target_source='matched_gt';modelconfig.perceptual_every_n_steps=1
  modelconfig.saliency_weighted_l1=False;modelconfig.densify_saliency_lambda=0.;modelconfig.max_gaussians=0
 if evaluation:config.load_checkpoint=None;config.load_dir=None
 trainer=config.setup(local_rank=0,world_size=1);init=[]
 with initialization_guard(receipt,deps.native_class,init.append):Trainer.setup(trainer,test_mode='val')
 if evaluation:
  data=torch.load(checkpoint,map_location='cpu',weights_only=False)
  if any('._vggt.' in k for k in data['pipeline']):raise RuntimeError('teacher in render checkpoint')
  trainer.pipeline.load_pipeline(data['pipeline'],data['step'])
  trainer.step=data['step']
  return trainer,oldrow,deps,init
 verified=make_real_prefix_verifier(oldrow['prefixdir'],deps.primitives,expected_meta_sha256=oldrow['prefix_metadata_sha256'])(trainer)
 sources=load_audited_sources(row['capture']);names=[Path(x).stem for x in trainer.pipeline.datamanager.train_dataset.image_filenames]
 if len(names)!=len(set(names)) or set(names)!=set(sources['train_stems']):raise RuntimeError('training split mismatch')
 return trainer,oldrow,deps,verified,sources,names

def train(row,out,end):
 import torch,numpy as np
 from nerfstudio.engine.trainer import Trainer
 from nerfstudio.engine.callbacks import TrainingCallbackLocation as Loc
 trainer,oldrow,deps,restored,sources,names=create(row,out)
 from fsgr.research.paired_state import rng_state,restore_rng,capture_sidecar,state_digest
 model=trainer.pipeline.model;cur={};origout=model.get_outputs;origloss=model.get_loss_dict
 if int(model.num_points)>5000000:raise RuntimeError('5M population resource guard')
 def outputs(camera):
  cur['stem']=names[int(camera.metadata['cam_idx'])];return origout(camera)
 model.get_outputs=outputs
 controls=U/'controls_v2_historical_map';sys.path.insert(0,str(controls))
 from attention_priority import attention_error_priority
 if row['context']=='aligned':
  from feature_steered_strategy import make_feature_steered_strategy
  model.strategy=make_feature_steered_strategy(**vars(model.strategy),saliency_lambda=.25,max_gaussians=0)
  model.strategy_state['saliency_sum']=None;model.strategy_state['saliency_count']=None
 def losses(_model,outputs,batch,metrics_dict=None):
  stem=cur.get('stem');idx=batch.get('image_idx');idx=int(idx.item() if hasattr(idx,'item') else idx)
  if not 0<=idx<len(names) or names[idx]!=stem:raise RuntimeError('training camera/target mismatch')
  result=origloss(outputs,batch,metrics_dict)
  if row['arm'] not in ('N','Z'):
   if _model._last_stem!=stem or _model._last_guide is None or _model._last_guide.tokens is None:raise RuntimeError('teacher guide mismatch')
  if row['context']=='aligned':
   guide=Path(sources['attention_dir'])/(stem+'.npz')
   with np.load(guide) as z:attention=torch.from_numpy(z['saliency'].astype(np.float32)).to(outputs['rgb'].device)
   gt=_model.composite_with_background(_model.get_gt_img(batch['image']),outputs['background']);rgb=outputs['rgb'].detach()
   if 'mask' in batch:
    mask=_model._downscale_if_required(batch['mask']).to(rgb);gt=gt*mask;rgb=rgb*mask
   priority,diag=attention_error_priority(attention,rgb,gt,mode='attention_error',patch_grid=(37,37));_model.info['saliency_map']=priority
  return result
 model.get_loss_dict=types.MethodType(losses,model)
 if row['arm'] not in ('N','Z'):
  origload=model._maybe_load_vggt
  def teacher(_model):
   if _model._vggt is not None:return origload()
   state=rng_state()
   try:return origload()
   finally:restore_rng(state)
  model._maybe_load_vggt=types.MethodType(teacher,model)
  for name in ('route_contract','route_adapter'):sys.modules.pop(name,None)
  from route_adapter import CandidateRouteAdapter
  CandidateRouteAdapter(trainer,row['arm'],Loc.AFTER_TRAIN_ITERATION,atol=1e-6,rtol=1e-5).install()
 import gsplat.strategy.ops as ops
 import gsplat.strategy.default as default
 for name in ('duplicate','split'):
  original=getattr(ops,name)
  def guard(*args,_name=name,_original=original,**kwargs):
   params=kwargs.get('params',args[0] if args else None);mask=kwargs.get('mask',args[3] if len(args)>3 else None)
   if len(params['means'])+int(mask.sum())>5000000:raise RuntimeError('5M population resource guard')
   return _original(*args,**kwargs)
  setattr(ops,name,guard);setattr(default,name,guard)
 with (out/'training_events.jsonl').open('x') as events:
  emit(events,{'event':'RESTORED','prefix':restored,'task':row})
  for step in range(1001,end+1):
   trainer.step=step
   with trainer.train_lock:
    trainer.pipeline.train()
    for cb in trainer.callbacks:cb.run_callback_at_location(step,Loc.BEFORE_TRAIN_ITERATION)
    loss,_,_=Trainer.train_iteration(trainer,step)
    if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite loss')
    for cb in trainer.callbacks:cb.run_callback_at_location(step,Loc.AFTER_TRAIN_ITERATION)
   if step==1001 or step==end or step%100==0:emit(events,{'event':'STEP','step':step,'population':int(model.num_points),'loss':float(loss.detach())})
  sys.path.insert(0,str(U/'checkpoint_teacher_exclusion_v1'))
  from serializer import save_exclusive
  target=out/('step-%09d.ckpt'%end);save=save_exclusive(trainer,end,target,teacher_required=row['arm'] not in ('N','Z'))
  side=capture_sidecar(trainer)
  with (out/'sidecar.pt').open('xb') as f:torch.save(side,f);f.flush();os.fsync(f.fileno())
  receipt={'status':'TRAIN_COMPLETE','row':row,'step':end,'checkpoint':save,'sidecar_sha256':sha(out/'sidecar.pt'),'gaussian_count':int(model.num_points),'prefix':restored,'saved_before_evaluation':True}
  write(out/'training_receipt.json',receipt)
  emit(events,{'event':'TRAIN_COMPLETE','checkpoint_bytes':save['bytes']})

def evaluate(row,out,end):
 import subprocess,torch,numpy as np
 from PIL import Image
 from torchmetrics.functional.image import peak_signal_noise_ratio,structural_similarity_index_measure
 from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
 receipt=json.loads((out/'training_receipt.json').read_text());checkpoint=out/('step-%09d.ckpt'%end)
 if receipt['status']!='TRAIN_COMPLETE' or receipt['step']!=end or sha(checkpoint)!=receipt['checkpoint']['sha256']:raise RuntimeError('training receipt/checkpoint mismatch')
 # New process creates fresh native pipeline with no training diagnostic hooks.
 trainer,oldrow,deps,init=create(row,out,evaluation=True,checkpoint=checkpoint);trainer.pipeline.eval();model=trainer.pipeline.model;dm=trainer.pipeline.datamanager
 plan=json.loads(Path(oldrow['source_plan']).read_text());split=json.loads((Path(plan['pack'])/'transforms.json').read_text());expected={Path(x).stem for x in split['val_filenames']}
 names=[Path(x).stem for x in dm.eval_dataset.image_filenames]
 if set(names)!=expected or len(names)!=len(expected):raise RuntimeError('validation identity mismatch')
 lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(trainer.pipeline.device).eval().requires_grad_(False)
 outdir=out/'evaluation';outdir.mkdir(exist_ok=False);rows=[]
 with torch.no_grad():
  for i,(camera,batch) in enumerate(dm.fixed_indices_eval_dataloader):
   idx=int(batch.get('image_idx',i));stem=names[idx];rgb=model.get_outputs_for_camera(camera.to(trainer.pipeline.device))['rgb'].float().clamp(0,1);gt=batch['image'].to(rgb)
   a,b=rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None];lpips.reset()
   metrics={'psnr':float(peak_signal_noise_ratio(a,b,data_range=1.)),'ssim':float(structural_similarity_index_measure(a,b,data_range=1.)),'lpips':float(lpips(a,b))}
   for kind,t in (('gt',gt),('pred',rgb)):Image.fromarray((t.cpu().numpy()*255).round().astype(np.uint8)).save(outdir/(f'{i:03d}_{kind}.png'))
   rows.append({'id':stem,'metrics':metrics,'gt':str(outdir/(f'{i:03d}_gt.png')),'pred':str(outdir/(f'{i:03d}_pred.png'))})
 if len(rows)!=len(expected) or {x['id'] for x in rows}!=expected:raise RuntimeError('validation view coverage')
 write(outdir/'float_rows.json',rows)
 cmd=['/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python',str(R/'dream.py'),str(outdir/'float_rows.json'),str(outdir/'dream_rows.json')]
 result=subprocess.run(cmd,capture_output=True,text=True,timeout=1200);(outdir/'dream.stdout').write_text(result.stdout);(outdir/'dream.stderr').write_text(result.stderr)
 if result.returncode:raise RuntimeError('dreamsim failed '+result.stderr[-1000:])
 rows=json.loads((outdir/'dream_rows.json').read_text());vals=[r['metrics']['dreamsim'] for r in rows];k=max(1,math.ceil(.2*len(vals)))
 result={'status':'VALIDATED_ONE_STEP_DIAGNOSTIC' if end==1001 else 'SCORED','step':end,'split':'validation','dreamsim_variant':'open_clip_vitb32','per_view':rows,'dreamsim_mean':sum(vals)/len(vals),'worst_20_percent_dreamsim':sum(sorted(vals,reverse=True)[:k])/k,'gaussian_count':receipt['gaussian_count']}
 for metric in ('psnr','ssim','lpips'):result[metric]=sum(r['metrics'][metric] for r in rows)/len(rows)
 if not all(math.isfinite(result[k]) for k in ('psnr','ssim','lpips','dreamsim_mean','worst_20_percent_dreamsim')):raise ValueError('nonfinite summary')
 write(out/'evaluation_summary.json',result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('train','eval'),required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 row=spec(a.index)
 if a.smoke:
  out=Path('/scratch/qzf7nj/wriva/fsgr_research/20261107_core44_worker_smoke_v2')/row['task_id'];end=1001
 else:
  approval=R/'RELEASE.json'
  if not approval.is_file():raise RuntimeError('FULL SCIENTIFIC EXECUTION BLOCKED: missing release receipt')
  release=json.loads(approval.read_text())
  if release.get('status')!='RELEASED_44' or release.get('core_manifest_sha256')!=sha(D/'CORE_MATRIX.json') or release.get('worker_sha256')!=sha(R/'worker.py') or release.get('input_lock_sha256')!=sha(D/'prelaunch_freeze_v2/INPUT_LOCK.json'):raise RuntimeError('release receipt mismatch')
  locked=json.loads((D/'prelaunch_freeze_v2/INPUT_LOCK.json').read_text())['scenes'][row['capture']]['files']
  for filename,expected in locked.items():
   if sha(filename)!=expected:raise RuntimeError('locked input changed '+filename)
  out=Path(row['output_dir']);end=29999
 if a.stage=='train':out.mkdir(parents=True,exist_ok=False);train(row,out,end)
 else:evaluate(row,out,end)
if __name__=='__main__':main()
