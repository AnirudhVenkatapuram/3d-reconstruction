"""Fixed, training-free2x2 diagnostic:2D anti-aliasing and needle-axis cap.

This is not a full Mip-Splatting reproduction or an FSGR novelty claim.
The cap affects the largest/second-largest axis ratio, preserving flat disks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


def cap_needle_axes(log_scales, maximum_ratio=10.):
    if not math.isfinite(maximum_ratio) or maximum_ratio < 1:
        raise ValueError("Needle ratio cap must be finite and at least one")
    second = log_scales.topk(2,dim=-1).values[:,-1:]
    return torch.minimum(log_scales,second+math.log(maximum_ratio))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-study',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise RuntimeError('Refusing existing diagnostic output')
    args.output.mkdir(parents=True)
    spec=json.loads((args.base_study/'spec.json').read_text())
    from nerfstudio.utils.eval_utils import eval_setup
    from PIL import Image
    from torchmetrics.functional.image import peak_signal_noise_ratio,structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    _,pipeline,checkpoint,step=eval_setup(Path(spec['config']),test_mode='val')
    if step!=29999:raise RuntimeError('Wrong base checkpoint')
    model=pipeline.model.eval().requires_grad_(False);dm=pipeline.datamanager
    torch.set_num_threads(4)
    original=model.gauss_params['scales'].detach().clone()
    original_mode=model.config.rasterize_mode
    if original_mode!='classic':raise RuntimeError('Expected classic rasterization base')
    lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(pipeline.device)
    variants=dict(frozen=dict(antialiased=False,cap=False),antialiased=dict(antialiased=True,cap=False),
                  needle_cap10=dict(antialiased=False,cap=True),both=dict(antialiased=True,cap=True))
    with torch.no_grad():
        for name,settings in variants.items():
            directory=args.output/name;pairs=directory/'pairs';pairs.mkdir(parents=True)
            model.config.rasterize_mode='antialiased' if settings['antialiased'] else 'classic'
            changed=cap_needle_axes(original) if settings['cap'] else original
            model.gauss_params['scales'].copy_(changed)
            rows=[]
            for index,(camera,batch) in enumerate(dm.fixed_indices_eval_dataloader):
                rgb=model.get_outputs_for_camera(camera.to(pipeline.device))['rgb'].clamp(0,1)
                gt=batch['image'].to(rgb)
                actual=int(batch.get('image_idx',index));source=Path(dm.eval_dataset.image_filenames[actual])
                canonical=torch.from_numpy(np.asarray(Image.open(source).convert('RGB')).copy()).to(gt)/255
                if rgb.shape!=canonical.shape or not torch.allclose(gt,canonical,atol=1e-7,rtol=0):
                    raise RuntimeError('Diagnostic pixel grid differs from canonical RGB')
                a,b=rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None]
                lpips.reset()
                row=dict(image_stem=source.stem,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    psnr=float(peak_signal_noise_ratio(a,b,data_range=1.)),
                    ssim=float(structural_similarity_index_measure(a,b,data_range=1.)),lpips=float(lpips(a,b)))
                for prefix,value in [('gt',gt),('pred',rgb)]:
                    path=pairs/f'{prefix}_{source.stem}.png'
                    Image.fromarray(np.round(value.cpu().numpy()*255).astype(np.uint8)).save(path)
                    row['ground_truth_sha256' if prefix=='gt' else 'prediction_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                rows.append(row)
            payload=dict(split='reconstruction_validation',num_images=len(rows),per_image=rows,
                aggregate={key:float(np.mean([r[key] for r in rows])) for key in ['psnr','ssim','lpips']},
                settings=settings,gaussians=int(model.num_points),changed_scale_fraction=float((changed!=original).any(dim=-1).float().mean()),
                checkpoint=str(checkpoint),training_steps=0,note='Inference diagnostic; no geometric ground truth or method novelty claim')
            (directory/'metrics.json').write_text(json.dumps(payload,indent=2)+'\n')
            print(name,payload['aggregate'],flush=True)
        model.gauss_params['scales'].copy_(original);model.config.rasterize_mode=original_mode


if __name__=='__main__':main()
