#!/usr/bin/env python3
"""Pinned primary metric on exact v2 canonical evaluation pairs (no index fallback)."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('/scratch/qzf7nj/models/dreamsim'))
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    metrics_path=args.evaluation/'metrics.json'
    output=args.evaluation/'metrics_dreamsim.json'
    if output.exists():
        raise SystemExit(f'Refusing existing score: {output}')
    version=importlib.metadata.version('dreamsim')
    if version != '0.2.1':
        raise SystemExit(f'Expected DreamSim0.2.1, got {version}')
    import torch
    from PIL import Image
    from dreamsim import dreamsim
    model,preprocess=dreamsim(pretrained=True,dreamsim_type='open_clip_vitb32',device=args.device,cache_dir=str(args.cache))
    model.eval()
    metrics=json.loads(metrics_path.read_text())
    distances=[]
    for row in metrics['per_image']:
        stem=row['image_stem'];pairs=args.evaluation/'pairs'
        gt=pairs/f'gt_{stem}.png';pred=pairs/f'pred_{stem}.png'
        if sha(gt) != row['ground_truth_sha256'] or sha(pred) != row['prediction_sha256']:
            raise RuntimeError(f'Pair hash changed for {stem}')
        with Image.open(gt) as g,Image.open(pred) as r:
            if g.size != r.size:
                raise RuntimeError('Mismatched pair pixel grid')
            a=preprocess(g.convert('RGB')).to(args.device);b=preprocess(r.convert('RGB')).to(args.device)
        with torch.no_grad():
            value=float(model(a,b).item())
        row['dreamsim']=value;distances.append(value)
    metrics['aggregate'].update(dreamsim=statistics.mean(distances),dreamsim_std=statistics.pstdev(distances),
                                dreamsim_type='open_clip_vitb32',dreamsim_version=version)
    parameters={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                for k,v in model.state_dict().items()}
    metrics['dreamsim_source']=dict(dreamsim_version=version,dreamsim_type='open_clip_vitb32',
                                   preprocessing=repr(preprocess),parameter_sha256=parameters,
                                   cache_dir=str(args.cache),device=args.device,script_sha256=sha(__file__),
                                   input_metrics_sha256=sha(metrics_path),quantization='rounded uint8 PNG from clamped float RGB')
    output.write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),num_images=len(distances),dreamsim=statistics.mean(distances))))

if __name__ == '__main__':
    main()
