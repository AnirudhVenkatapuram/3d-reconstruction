#!/usr/bin/env python3
"""Score exact same canonical RGB arrays for both renderer representations.

DreamSim is computed separately from these hashed lossless pairs using the pinned
DreamSim environment. This script never derives GT from renderer composites.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--query-pack', type=Path, help='Override data with a pack containing identical inputs and remapped test poses')
    args=p.parse_args()
    if args.output.exists():
        raise SystemExit(f'Refusing existing evaluation output: {args.output}')
    args.output.mkdir(parents=True)
    import numpy as np
    from PIL import Image
    import torch
    from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from nerfstudio.utils.eval_utils import eval_setup
    def use_query_pack(config):
        pack = args.query_pack.resolve()
        config.data = pack
        config.pipeline.datamanager.data = pack
        config.pipeline.datamanager.dataparser.data = pack
        return config

    config,pipeline,checkpoint,step=eval_setup(
        args.config, test_mode='test', update_config_callback=use_query_pack if args.query_pack else None)
    pipeline.eval()
    manager=pipeline.datamanager
    lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(pipeline.device)
    pairs=args.output/'pairs';pairs.mkdir()
    rows=[]
    for index,(camera,batch) in enumerate(manager.fixed_indices_eval_dataloader):
        start=time.monotonic()
        with torch.no_grad():
            output=pipeline.model.get_outputs_for_camera(camera=camera)
        pred=output['rgb'].detach().float().clamp(0,1)
        gt=batch['image'].detach().to(pred.device).float()
        if gt.shape[-1] != 3 or gt.shape != pred.shape:
            raise RuntimeError(f'RGB shape mismatch: {gt.shape}, {pred.shape}')
        image_idx=batch.get('image_idx',index)
        image_idx=int(image_idx.item()) if hasattr(image_idx,'item') else int(image_idx)
        source=Path(manager.eval_dataset.image_filenames[image_idx])
        # This protects against hidden renderer-specific undistort/crop/resizing.
        reference=torch.from_numpy(np.asarray(Image.open(source).convert('RGB')).copy()).to(gt.device).float()/255.
        if gt.shape != reference.shape or not torch.allclose(gt,reference,atol=1e-7,rtol=0):
            raise RuntimeError(f'Runtime GT differs from canonical source: {source}')
        a=pred.permute(2,0,1).unsqueeze(0);b=gt.permute(2,0,1).unsqueeze(0)
        with torch.no_grad():
            psnr=float(peak_signal_noise_ratio(a,b,data_range=1.0))
            ssim=float(structural_similarity_index_measure(a,b,data_range=1.0))
            lpips.reset(); value=float(lpips(a,b))
        stem=source.stem
        for prefix,tensor in [('gt',gt),('pred',pred)]:
            array=(tensor.cpu().numpy()*255).round().astype(np.uint8)
            Image.fromarray(array).save(pairs/f'{prefix}_{stem}.png')
        rows.append(dict(image_stem=stem,image_filename=str(source),source_sha256=sha(source),
                         ground_truth_sha256=sha(pairs/f'gt_{stem}.png'),prediction_sha256=sha(pairs/f'pred_{stem}.png'),
                         width=int(pred.shape[1]),height=int(pred.shape[0]),psnr=psnr,ssim=ssim,lpips=value,
                         seconds=time.monotonic()-start))
    if not rows:
        raise RuntimeError('No evaluation images')
    aggregate={}
    for key in ['psnr','ssim','lpips']:
        aggregate[key]=statistics.mean(r[key] for r in rows)
        aggregate[key+'_std']=statistics.pstdev(r[key] for r in rows)
    weights={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
             for k,v in lpips.net.state_dict().items()}
    payload=dict(schema_version=2,experiment_name=config.experiment_name,method_name=config.method_name,
                 checkpoint=str(checkpoint),step=step,split='test',num_images=len(rows),aggregate=aggregate,
                 per_image=rows,metric_protocol=dict(psnr_data_range=1.0,ssim_data_range=1.0,
                 lpips_net='alex',lpips_normalize=True,torchmetrics=importlib.metadata.version('torchmetrics'),
                 lpips_parameter_sha256=weights),config_sha256=sha(args.config),evaluator_sha256=sha(__file__))
    (args.output/'metrics.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),num_images=len(rows),aggregate=aggregate)))

if __name__ == '__main__':
    main()
