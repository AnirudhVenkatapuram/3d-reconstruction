"""CPU real FullImageDatamanager train and validation batches, no training."""
import argparse,contextlib,io,json,os,traceback
import torch
from unittest.mock import patch
from pathlib import Path
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig
from candidate_parser import FixedSplitParser
R=Path(__file__).resolve().parent;BASE=R.parent
p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);arg=p.parse_args();audit=json.loads((R/'AUDIT_RESULT.json').read_text());assert audit['status']=='PASS_ALL_SIX_LOADER_DIMENSIONS_ONLY'
names=sorted(audit['scenes']);name=names[arg.index];scene=audit['scenes'][name];split=json.loads((BASE/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json').read_text())['scenes'][name];FixedSplitParser.candidate=split
result={'scene':name,'status':'FAIL','job_id':os.environ.get('SLURM_JOB_ID'),'array_index':arg.index}
try:
 cfg=ColmapDataParserConfig(data=Path(scene['data_root']),colmap_path=Path('sparse/0'),images_path=Path('images'),downscale_factor=scene['downscale_factor'],eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True);cfg._target=FixedSplitParser
 dc=FullImageDatamanagerConfig(dataparser=cfg,cache_images='cpu',cache_images_type='float32',camera_res_scale_factor=1.,train_cameras_sampling_seed=42)
 with contextlib.redirect_stdout(io.StringIO()), patch.object(torch.Tensor,'pin_memory',lambda self,*args,**kwargs:self):dm=dc.setup(device='cpu',test_mode='val');camera,batch=dm.next_train(0)
 idx=int(batch['image_idx']);name_train=dm.train_dataset.image_filenames[idx].name
 if name_train not in set(split['training']) or int(camera.metadata['cam_idx'])!=idx:raise RuntimeError('training camera/batch identity mismatch')
 def shape_check(cam,b):
  dims=(int(cam.width.reshape(-1)[0]),int(cam.height.reshape(-1)[0]));shape=tuple(b['image'].shape)
  if len(shape)!=3 or dims!=(shape[1],shape[0]):raise RuntimeError('decoded batch camera shape mismatch')
  return {'camera_wh':dims,'image_shape':shape,'keys':sorted(b.keys())}
 train=shape_check(camera,batch)
 with contextlib.redirect_stdout(io.StringIO()), patch.object(torch.Tensor,'pin_memory',lambda self,*args,**kwargs:self):camera_v,batch_v=dm.next_eval_image(0)
 valid=shape_check(camera_v,batch_v);val_idx=int(batch_v['image_idx']);valname=dm.eval_dataset.image_filenames[val_idx].name
 if valname not in set(split['validation']):raise RuntimeError('evaluation identity outside validation split')
 result.update(status='PASS_ACTUAL_CPU_BATCH_ONLY',train_stem=name_train,validation_stem=valname,train_batch=train,validation_batch=valid,training_count=len(dm.train_dataset),validation_count=len(dm.eval_dataset),limitations=['does not execute GPU trainer or verify source resize provenance','official SfM camera and points include held-out registration','teacher context not verified','CPU-only probe replaces tensor pin_memory with identity; GPU pinned-memory path not checked'])
except BaseException as exc:result.update(error=repr(exc),traceback=traceback.format_exc())
out=R/'BATCH_RESULTS_v2';out.mkdir(exist_ok=True)
with (out/(name+'.json')).open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
print(name,result['status'],result.get('error',''),flush=True)
if result['status']!='PASS_ACTUAL_CPU_BATCH_ONLY':raise SystemExit(1)
