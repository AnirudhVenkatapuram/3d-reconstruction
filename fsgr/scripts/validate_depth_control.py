"""Score only canonical validation images after a fixed-depth-control run."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch


def main(run,arm):
    from nerfstudio.utils.eval_utils import eval_setup
    from PIL import Image
    from torchmetrics.functional.image import peak_signal_noise_ratio,structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    spec=json.loads((run/'spec.json').read_text());directory=run/arm
    complete=json.loads((directory/'training_complete.json').read_text())
    def configure(config):config.load_step=29999;return config
    _,pipeline,checkpoint,step=eval_setup(Path(complete['config']),test_mode='val',update_config_callback=configure)
    if step!=29999:raise RuntimeError('Wrong full-training checkpoint')
    pipeline.eval();model=pipeline.model;dm=pipeline.datamanager
    names=list(dm.eval_dataset.image_filenames)
    transforms=json.loads((Path(spec['pack'])/'transforms.json').read_text())
    expected={Path(name).stem for name in transforms['val_filenames']}
    if {Path(name).stem for name in names}!=expected:raise RuntimeError('Unexpected validation split')
    output=directory/'validation';pairs=output/'pairs';pairs.mkdir(parents=True)
    lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(pipeline.device)
    rows=[]
    with torch.no_grad():
        for index,(camera,batch) in enumerate(dm.fixed_indices_eval_dataloader):
            rgb=model.get_outputs_for_camera(camera.to(pipeline.device))['rgb'].float().clamp(0,1)
            gt=batch['image'].to(rgb);source=Path(names[int(batch.get('image_idx',index))])
            canonical=torch.from_numpy(np.asarray(Image.open(source).convert('RGB')).copy()).to(rgb)/255
            if gt.shape!=canonical.shape or not torch.allclose(gt,canonical,atol=1e-7,rtol=0):
                raise RuntimeError('Validation pixels differ from canonical source')
            a,b=rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None];lpips.reset()
            row=dict(image_stem=source.stem,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                psnr=float(peak_signal_noise_ratio(a,b,data_range=1.)),
                ssim=float(structural_similarity_index_measure(a,b,data_range=1.)),lpips=float(lpips(a,b)))
            for prefix,value in (('gt',gt),('pred',rgb)):
                path=pairs/f'{prefix}_{source.stem}.png';Image.fromarray((value.cpu().numpy()*255).round().astype(np.uint8)).save(path)
                row['ground_truth_sha256' if prefix=='gt' else 'prediction_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(row)
    result=dict(split='validation',step=step,checkpoint=str(checkpoint),num_images=len(rows),per_image=rows,
        aggregate={key:float(np.mean([row[key] for row in rows])) for key in ('psnr','ssim','lpips')},
        reporting_test_scored=False)
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
