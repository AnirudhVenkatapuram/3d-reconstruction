"""Training-prior camera-clearance cleanup; immutable fields and validation only."""
from pathlib import Path
import gc,hashlib,json,sys
import numpy as np
import torch
from scipy.spatial import cKDTree
from PIL import Image
from nerfstudio.utils.eval_utils import eval_setup
from torchmetrics.functional.image import peak_signal_noise_ratio,structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from fsgr.research.camera_clearance import normalized_camera_distance

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def hashes(model):return {k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in model.gauss_params.items()}
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());torch.set_num_threads(4)
for filename,digest in spec['source_sha256'].items():
 if sha(run/'source'/filename)!=digest:raise RuntimeError('Clearance source changed')
for case in spec['cases']:
 protocol=case['protocol'];directory=run/case['name'];directory.mkdir()
 def configure(config):config.load_step=29999;return config
 _,pipeline,checkpoint,step=eval_setup(Path(case['config']),test_mode='val',update_config_callback=configure);assert step==29999
 pipeline.eval();model=pipeline.model;dm=pipeline.datamanager;before=hashes(model);original=model.opacities.detach().clone()
 teacher=Path(case['depth_cache']);index=json.loads((teacher/'index.json').read_text());names=[Path(p).stem for p in dm.train_dataset.image_filenames]
 if set(index['entries'])!=set(names) or not index['training_only']:raise RuntimeError('Camera radii must use exactly training images')
 pack=Path(dm.config.dataparser.data)
 if sha(pack/'transforms.json')!=index['transforms_sha256']:raise RuntimeError('Clearance target camera/split JSON mismatch')
 scales=[]
 for stem in names:
  entry=index['entries'][stem];path=teacher/entry['npz'];assert sha(path)==entry['sha256']
  with np.load(path) as data:
   valid=data['mask'].astype(bool)&np.isfinite(data['depth'])&(data['depth']>0)
   if 'confidence' in data:valid &= data['confidence']>1
   if valid.sum()<100:raise RuntimeError('Insufficient reliable depth for a camera-clearance radius')
   scales.append(float(np.quantile(data['depth'][valid],.05)))
 centers=dm.train_dataset.cameras.camera_to_worlds[:,:3,3].to(model.means)
 prior_scales=torch.as_tensor(scales,device=model.means.device,dtype=model.means.dtype)
 with torch.no_grad():score=normalized_camera_distance(model.means,centers,prior_scales)
 with np.load(case['support_cloud']) as data:cloud=data['xyz']
 cloud_info=json.loads(Path(case['support_provenance']).read_text())
 if not cloud_info['training_only'] or {row['stem'] for row in cloud_info['per_image']}!=set(names):raise RuntimeError('Support cloud uses another split')
 support_distance=cKDTree(cloud).query(model.means.detach().cpu().numpy(),k=1,workers=4)[0]
 support_margin=.5*.25*float(np.median(scales));unsupported=torch.as_tensor(support_distance>support_margin,device=score.device)
 lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(pipeline.device)
 variants=[('frozen',0.,False),('empty10',.1,False),('empty25',.25,False),('guard10',.1,True),('guard25',.25,True)]
 try:
  with torch.no_grad():
   for label,fraction,guard in variants:
    mask=(score<fraction)&(unsupported if guard else torch.ones_like(unsupported));model.opacities.copy_(original);model.opacities[mask]=-30
    out=directory/label;pairs=out/'pairs';pairs.mkdir(parents=True);np.save(out/'suppressed_indices.npy',torch.where(mask)[0].cpu().numpy());rows=[]
    for i,(camera,batch) in enumerate(dm.fixed_indices_eval_dataloader):
     rgb=model.get_outputs_for_camera(camera.to(pipeline.device))['rgb'].float().clamp(0,1);gt=batch['image'].to(rgb);actual=int(batch.get('image_idx',i));path=Path(dm.eval_dataset.image_filenames[actual])
     canonical=torch.from_numpy(np.asarray(Image.open(path).convert('RGB')).copy()).to(rgb)/255
     assert rgb.shape==canonical.shape and torch.allclose(gt,canonical,atol=1e-7,rtol=0)
     a,b=rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None];lpips.reset()
     row=dict(image_stem=path.stem,source_sha256=sha(path),psnr=float(peak_signal_noise_ratio(a,b,data_range=1.)),ssim=float(structural_similarity_index_measure(a,b,data_range=1.)),lpips=float(lpips(a,b)))
     for prefix,value in [('gt',gt),('pred',rgb)]:
      target=pairs/f'{prefix}_{path.stem}.png';Image.fromarray((value.cpu().numpy()*255).round().astype(np.uint8)).save(target);row['ground_truth_sha256' if prefix=='gt' else 'prediction_sha256']=sha(target)
     rows.append(row)
    data=dict(split='validation',step=step,checkpoint=str(checkpoint),num_images=len(rows),per_image=rows,aggregate={key:float(np.mean([r[key] for r in rows])) for key in ['psnr','ssim','lpips']},
     suppressed_gaussians=int(mask.sum()),total_gaussians=int(model.num_points),opacity_mask_only=True,geometry_support_guard=guard,radius_fraction=fraction,support_margin=support_margin,
     camera_radii=(prior_scales*fraction).cpu().tolist(),training_images=names,teacher_cache_index_sha256=sha(teacher/'index.json'),support_cloud_sha256=sha(case['support_cloud']),
     reporting_test_scored=False,optimizer_updates=0,note='Heuristic camera-empty-volume cleanup, not certified free space, not a FreeNeRF reproduction or a new FSGR architecture claim.')
    (out/'metrics.json').write_text(json.dumps(data,indent=2)+'\n');print(case['name'],label,'suppressed',int(mask.sum()),data['aggregate'],flush=True)
 finally:
  with torch.no_grad():model.opacities.copy_(original)
 if before!=hashes(model):raise RuntimeError('Frozen Gaussian parameters changed')
 (directory/'FROZEN_AUDIT.json').write_text(json.dumps(dict(parameters_unchanged=True,parameter_sha256=before,optimizer_updates=0,training_prior_only=True,reporting_test_scored=False),indent=2)+'\n')
 del pipeline,model,dm,score,centers,prior_scales,lpips;gc.collect();torch.cuda.empty_cache()
