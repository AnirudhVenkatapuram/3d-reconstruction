"""Read-only Gaussian lesion at one failing TRAINING camera; diagnostic only."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch

run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text())
from nerfstudio.utils.eval_utils import eval_setup
from PIL import Image
from torchmetrics.functional.image import peak_signal_noise_ratio,structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def hashes(model):return {k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in model.gauss_params.items()}
def configure(c):c.load_step=29999;return c
_,pipeline,checkpoint,step=eval_setup(Path(spec['config']),test_mode='val',update_config_callback=configure);assert step==29999
pipeline.eval();model=pipeline.model;dm=pipeline.datamanager;torch.set_num_threads(4)
before=hashes(model);old_opacity=model.opacities.detach().clone();names=[Path(p).stem for p in dm.train_dataset.image_filenames];assert spec['selection_stem'] in names
camera=dm.train_dataset.cameras[names.index(spec['selection_stem']):names.index(spec['selection_stem'])+1].to(pipeline.device)
with torch.no_grad():
 output=model.get_outputs_for_camera(camera);info=model.info
 conic=info['conics'][0];det=(conic[:,0]*conic[:,2]-conic[:,1].square()).clamp_min(1e-20)
 radii=info['radii'][0]
 if radii.ndim==2:radii=radii.amax(-1)
 visible=radii>0;mass=model.opacities.sigmoid().squeeze(-1)/det.sqrt();mass=torch.where(visible,mass,torch.zeros_like(mass));order=mass.argsort(descending=True)
 top=order[:1000];depths=info['depths'][0]
 records=[dict(index=int(k),projected_mass=float(mass[k]),radius_pixels=float(radii[k]),camera_z=float(depths[k]),opacity=float(old_opacity[k].sigmoid()),
  scales=model.scales[k].exp().cpu().tolist(),means=model.means[k].cpu().tolist()) for k in top[:30]]
 (run/'ranked_gaussians.json').write_text(json.dumps(records,indent=2)+'\n')
 np.save(run/'ranked_gaussian_indices.npy',order.cpu().numpy())
 lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(pipeline.device)
 try:
  for remove in [0,1,10,100,1000]:
   model.opacities.copy_(old_opacity)
   if remove:model.opacities[order[:remove]]=-30
   directory=run/f'remove_{remove}';pairs=directory/'pairs';pairs.mkdir(parents=True);rows=[]
   for index,(cam,batch) in enumerate(dm.fixed_indices_eval_dataloader):
    rgb=model.get_outputs_for_camera(cam.to(pipeline.device))['rgb'].float().clamp(0,1);gt=batch['image'].to(rgb);actual=int(batch.get('image_idx',index));path=Path(dm.eval_dataset.image_filenames[actual])
    canonical=torch.from_numpy(np.asarray(Image.open(path).convert('RGB')).copy()).to(gt)/255
    assert rgb.shape==canonical.shape and torch.allclose(gt,canonical,atol=1e-7,rtol=0)
    a,b=rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None];lpips.reset()
    row=dict(image_stem=path.stem,source_sha256=sha(path),psnr=float(peak_signal_noise_ratio(a,b,data_range=1.)),ssim=float(structural_similarity_index_measure(a,b,data_range=1.)),lpips=float(lpips(a,b)))
    for prefix,value in [('gt',gt),('pred',rgb)]:
     target=pairs/f'{prefix}_{path.stem}.png';Image.fromarray((value.cpu().numpy()*255).round().astype(np.uint8)).save(target);row['ground_truth_sha256' if prefix=='gt' else 'prediction_sha256']=sha(target)
    rows.append(row)
   data=dict(split='validation',step=step,num_images=len(rows),per_image=rows,aggregate={key:float(np.mean([r[key] for r in rows])) for key in ['psnr','ssim','lpips']},
    removed_gaussians=remove,total_gaussians=int(model.num_points),checkpoint=str(checkpoint),optimizer_updates=0,reporting_test_scored=False,
    diagnostic='Gaussian rank selected at a failing training camera; not a deployable pruning algorithm or geometric accuracy claim')
   (directory/'metrics.json').write_text(json.dumps(data,indent=2)+'\n');print('LESION',remove,data['aggregate'],flush=True)
 finally:model.opacities.copy_(old_opacity)
assert before==hashes(model)
(run/'FROZEN_AUDIT.json').write_text(json.dumps({'parameters_unchanged':True,'parameter_sha256':before,'optimizer_updates':0,'selection_camera_is_training':True,'reporting_test_scored':False},indent=2)+'\n')
