"""One training image, step-1001 matched-GT preprocessing vs historical cache."""
import hashlib,json,os,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from fsgr.vggt_backbone import load_frozen_vggt,vggt_aggregate
from fsgr.feature_extraction import select_perceptual_tokens
R=Path(__file__).resolve().parent; inputs=json.loads((R/'INPUTS.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def run():
 for name,rec in inputs['files'].items():
  if sha(rec['path'])!=rec['sha256']:raise RuntimeError('input hash mismatch '+name)
 torch.set_num_threads(12); started=time.monotonic(); image=np.asarray(Image.open(inputs['files']['image']['path']),dtype=np.uint8)
 if image.ndim!=3 or image.shape[-1]!=3:raise RuntimeError('requires unmasked RGB image')
 rgb=torch.from_numpy(image.copy()).float()/255
 # Exact native resize_image: area-convolution at d=4 for step 1001.
 weight=torch.full((1,1,4,4),1/16,dtype=torch.float32)
 target=F.conv2d(rgb.permute(2,0,1)[:,None],weight,stride=4).squeeze(1).permute(1,2,0)
 chw=F.interpolate(target.permute(2,0,1)[None],size=(518,518),mode='bilinear',align_corners=False).unsqueeze(0)
 teacher=load_frozen_vggt(inputs['teacher_snapshot'],device=torch.device('cpu'),vggt_path=inputs['vggt_source'])
 with torch.no_grad():layers,start=vggt_aggregate(teacher,chw); live=select_perceptual_tokens(layers,start,-1).reshape(-1,2048).float()
 with np.load(inputs['files']['cached_npz']['path']) as z:cached=torch.from_numpy(np.asarray(z['tokens'],dtype=np.float32).copy())
 if cached.shape!=live.shape:raise RuntimeError('token shapes disagree')
 delta=live-cached; mse=float(delta.square().mean());cos=float(F.cosine_similarity(live.flatten(),cached.flatten(),dim=0));per=F.cosine_similarity(live,cached,dim=-1)
 return {'status':'COMPLETE_ONE_CPU_IMAGE_ONLY','stem':inputs['stem'],'training_step':1001,'input_shape':list(image.shape),'native_downscale_factor':4,'mask':'none per transforms','background':'black, no alpha','tensor_shape':list(live.shape),'mse':mse,'global_cosine_similarity':cos,'mean_patch_cosine':float(per.mean()),'min_patch_cosine':float(per.min()),'max_abs_difference':float(delta.abs().max()),'mean_abs_difference':float(delta.abs().mean()),'user_tolerance_mse_or_cosine':mse<1e-6 or cos>0.9999,'bitwise_equal':bool(torch.equal(live,cached)),'elapsed_seconds':time.monotonic()-started,'limitations':['one image and one training resolution','CPU float32 vs CUDA output not verified','historical cached tokens fp16','this does not establish all-image or all-training-stage equivalence'],'job_id':os.environ.get('SLURM_JOB_ID')}
try:result=run()
except BaseException as exc:result={'status':'FAILED','error':repr(exc),'traceback':traceback.format_exc(),'job_id':os.environ.get('SLURM_JOB_ID')}
with (R/'RESULT.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
if result['status']=='FAILED':raise SystemExit(1)
