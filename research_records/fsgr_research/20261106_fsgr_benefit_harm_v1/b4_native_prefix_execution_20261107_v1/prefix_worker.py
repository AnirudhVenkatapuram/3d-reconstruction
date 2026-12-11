"""Draft strong-SfM native 0..1000 prefixes; never run until B4 release."""
import argparse,hashlib,json,os,random,sys,types
from pathlib import Path
import numpy as np
import torch
from candidate_parser import FixedSplitParser
R=Path(__file__).resolve().parent;BASE=R.parent
SOURCE=BASE.parent/'20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1'
PAIRED_SOURCE=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
sys.path.insert(0,str(PAIRED_SOURCE))
from fsgr.research.paired_state import capture_sidecar,restore_sidecar,restore_rng,component_digests,state_digest
from nerfstudio.configs.method_configs import method_configs
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
from nerfstudio.engine.trainer import Trainer
from nerfstudio.engine.callbacks import TrainingCallbackLocation as Loc
import copy

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(path,obj):
 with Path(path).open('x') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def main():
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);a=p.parse_args()
 manifest=json.loads((R/'PREFIX_MATRIX.json').read_text());row=manifest['rows'][a.index]
 if row['index']!=a.index or len(manifest['rows'])!=12:raise RuntimeError('draft row mismatch')
 # Explicitly authorized native prefixes only. B4 outcomes remain unopened.
 from nerfstudio.engine.callbacks import TrainingCallbackLocation as Loc
 if manifest.get('status')!='USER_AUTHORIZED_PENDING_INPUT_AUDIT':raise RuntimeError('wrong prefix authorization')
 proof=json.loads((R/'BATCH_RECEIPT.json').read_text())
 if proof.get('status')!='PASS_ALL_SIX_ACTUAL_CPU_BATCH_ONLY':raise RuntimeError('actual CPU data-manager batch audit not passed')
 audit=json.loads((R/'AUDIT_RESULT.json').read_text());record=audit['scenes'][row['scene']]
 if audit['status']!='PASS_ALL_SIX_LOADER_DIMENSIONS_ONLY' or not record['status'].startswith('PASS'):raise RuntimeError('scene audit incomplete')
 if json.loads((R/'INTRINSICS_RESULT.json').read_text())['status']!='PASS_ALL_SIX':raise RuntimeError('camera convention check incomplete')
 split_path=BASE/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json'
 if sha(split_path)!='c17449619833cba8149e582886313affd49b49a00ed461c35fb5266ed2ac601e':raise RuntimeError('fixed split hash mismatch')
 prior=SOURCE/'INPUT_LOADER_AUDIT.json';inventory=SOURCE/'PROSPECTIVE_INVENTORY.json'
 if sha(prior)!='d1465f16981d750b22d75863b3e1f93314bce73af4d60eb1b92425d27bac279f' or sha(inventory)!='f169a5aef890f9af05a6a6067ad05836c1b6c8d219a64b2e76f2c606bff19474':raise RuntimeError('input audit hash mismatch')
 inp=json.loads(prior.read_text())['scenes'][row['scene']]['images'];folder='images_4' if record['downscale_factor']==4 else 'images'
 root=Path(record['data_root']);names0=json.loads(split_path.read_text())['scenes'][row['scene']]['training']
 for name in names0:
  p=root/folder/name
  if sha(p)!=inp[folder]['files'][name]['sha256']:raise RuntimeError('training image hash mismatch '+str(p))
 inventory_scene=json.loads(inventory.read_text())['scenes'][row['scene']]['colmap_models'][0]
 for file,expected in [('cameras.bin',record['camera_sha256']),('images.bin',inventory_scene['images_bin_sha256']),('points3D.bin',inventory_scene['points3D_bin_sha256'])]:
  if sha(root/'sparse/0'/file)!=expected:raise RuntimeError('COLMAP file mismatch '+file)
 if torch.cuda.get_device_name()!='NVIDIA RTX A6000':raise RuntimeError('A6000 required')
 seeds=json.loads((BASE/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json').read_text());FixedSplitParser.candidate=seeds['scenes'][row['scene']]
 train_ids=set(FixedSplitParser.candidate['training']);out=Path(row['output_dir']);out.mkdir(parents=True,exist_ok=False)
 random.seed(row['seed']);np.random.seed(row['seed']);torch.manual_seed(row['seed']);torch.cuda.manual_seed_all(row['seed'])
 cfg=copy.deepcopy(method_configs['splatfacto']);cfg._target=Trainer;cfg.machine.seed=row['seed'];cfg.output_dir=out/'training';cfg.max_num_iterations=1001
 cfg.experiment_name=row['scene']+'_s'+str(row['seed']);cfg.timestamp='fixed';cfg.vis='tensorboard';cfg.viewer.quit_on_train_completion=True
 cfg.steps_per_eval_batch=cfg.steps_per_eval_image=cfg.steps_per_eval_all_images=1000000000
 cfg.pipeline.model.random_init=False;cfg.pipeline.model.camera_optimizer.mode='off';cfg.pipeline.model.background_color='black';cfg.pipeline.model.use_absgrad=True
 parser=ColmapDataParserConfig(data=Path(record['data_root']),colmap_path=Path('sparse/0'),images_path=Path('images'),downscale_factor=record['downscale_factor'],eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True);parser._target=FixedSplitParser
 cfg.pipeline.datamanager.dataparser=parser;cfg.pipeline.datamanager.camera_res_scale_factor=1.;cfg.pipeline.datamanager.train_cameras_sampling_seed=row['seed'];cfg.pipeline.datamanager.cache_images='cpu';cfg.pipeline.datamanager.cache_images_type='float32'
 trainer=cfg.setup(local_rank=0,world_size=1);Trainer.setup(trainer,test_mode='val');model=trainer.pipeline.model;dm=trainer.pipeline.datamanager
 names=[p.name for p in dm.train_dataset.image_filenames]
 if set(names)!=train_ids or int(model.num_points)!=record['points']:raise RuntimeError('train split or sparse point init mismatch')
 import gsplat.strategy.ops as ops
 import gsplat.strategy.default as native_ops
 for name in ('duplicate','split'):
  original=getattr(ops,name)
  def guard(*args,_original=original,**kwargs):
   params=kwargs.get('params',args[0] if args else None);mask=kwargs.get('mask',args[3] if len(args)>3 else None)
   if len(params['means'])+int(mask.sum())>5000000:raise RuntimeError('common 5M guard')
   return _original(*args,**kwargs)
  setattr(ops,name,guard);setattr(native_ops,name,guard)
 events=(out/'training_events.jsonl').open('x')
 for step in range(1001):
  trainer.step=step
  with trainer.train_lock:
   trainer.pipeline.train()
   for cb in trainer.callbacks:cb.run_callback_at_location(step,Loc.BEFORE_TRAIN_ITERATION)
   loss,_,_=Trainer.train_iteration(trainer,step)
   if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite training loss')
   for cb in trainer.callbacks:cb.run_callback_at_location(step,Loc.AFTER_TRAIN_ITERATION)
  if int(model.num_points)>5000000:raise RuntimeError('common 5M guard')
  if step%100==0 or step==1000:
   events.write(json.dumps({'event':'STEP','step':step,'population':int(model.num_points)})+'\n');events.flush();os.fsync(events.fileno())
 events.close()
 grad=model.strategy_state.get('grad2d');count=model.strategy_state.get('count')
 if grad is None or count is None:raise RuntimeError('ADC buffers absent')
 g_nonzero=int(torch.count_nonzero(grad));c_nonzero=int(torch.count_nonzero(count))
 if g_nonzero or c_nonzero:raise RuntimeError('step1000 ADC buffers not zero after callback: %d %d'%(g_nonzero,c_nonzero))
 # Add source-ancestor identity after all step1000 callbacks, before sidecar.
 model.strategy_state['research_prefix_ancestor']=torch.arange(model.num_points,device=model.means.device,dtype=torch.int64)
 Trainer.save_checkpoint(trainer,1000);ckpt=trainer.checkpoint_dir/'step-000001000.ckpt';side=capture_sidecar(trainer);digests=component_digests(trainer,side)
 with (out/'sidecar.pt').open('xb') as f:torch.save(side,f);f.flush();os.fsync(f.fileno())
 first={};origout=model.get_outputs;origloss=model.get_loss_dict
 def outputs(camera):
  result=origout(camera);idx=int(camera.metadata['cam_idx']);first.update(rgb=state_digest(result['rgb']),camera=state_digest(camera),stem=Path(dm.train_dataset.image_filenames[idx]).stem);return result
 def losses(outputs,batch,metrics_dict=None):
  result=origloss(outputs,batch,metrics_dict);first['losses']=state_digest(result);return result
 try:
  model.get_outputs=outputs;model.get_loss_dict=losses;trainer.pipeline.train()
  for cb in trainer.callbacks:cb.run_callback_at_location(1001,Loc.BEFORE_TRAIN_ITERATION)
  with torch.autocast(device_type='cuda',enabled=trainer.mixed_precision):trainer.pipeline.get_train_loss_dict(step=1001)
 finally:
  model.get_outputs=origout;model.get_loss_dict=origloss;restore_sidecar(trainer,side);restore_rng(side['rng'])
 if component_digests(trainer)!=digests or set(first)!={'rgb','camera','stem','losses'}:raise RuntimeError('prefix first-forward probe mutated state')
 write(out/'paired_prefix.json',{'step':1000,'next_step':1001,'checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt),'sidecar_sha256':sha(out/'sidecar.pt'),'component_digests':digests,'first_forward':first,'scene':row['scene'],'seed':row['seed'],'source_calibration':'target-assisted supplied SfM','step1000_adc_buffers':{'grad2d_nonzero':g_nonzero,'count_nonzero':c_nonzero},'status':'PREFIX_PREPARED_NEEDS_INDEPENDENT_RESTORE_AUDIT'})
if __name__=='__main__':main()
