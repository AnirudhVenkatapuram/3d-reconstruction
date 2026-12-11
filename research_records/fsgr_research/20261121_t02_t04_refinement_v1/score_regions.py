"""Fixed-grid reference-based diagnostics; no failure-class inference."""
import argparse,json,math,importlib.metadata
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from dreamsim import dreamsim

def main():
    p=argparse.ArgumentParser();p.add_argument('evaluation',type=Path);a=p.parse_args()
    rows=json.loads((a.evaluation/'float_rows.json').read_text())
    if importlib.metadata.version('dreamsim')!='0.2.1': raise RuntimeError('DreamSim version mismatch')
    model,preprocess=dreamsim(pretrained=True,device='cuda',dreamsim_type='open_clip_vitb32',cache_dir='/scratch/qzf7nj/models/dreamsim')
    model.eval();output=[]
    with torch.no_grad():
        for row in rows:
            pred=Image.open(row['pred']).convert('RGB');gt=Image.open(row['gt']).convert('RGB')
            if pred.size!=gt.size: raise RuntimeError('unaligned image dimensions')
            width,height=gt.size
            for y in range(3):
                for x in range(3):
                    box=(x*width//3,y*height//3,(x+1)*width//3,(y+1)*height//3)
                    aa,bb=pred.crop(box),gt.crop(box)
                    distance=float(model(preprocess(aa).to('cuda'),preprocess(bb).to('cuda')).item())
                    ap=np.asarray(aa,dtype=np.float32)/255;bp=np.asarray(bb,dtype=np.float32)/255
                    mse=float(np.mean((ap-bp)**2));psnr=-10*math.log10(max(mse,1e-12))
                    # Reference-aligned finite-difference error is not a blur classifier.
                    errors=[np.mean(np.abs(np.diff(ap,axis=d)-np.diff(bp,axis=d))) for d in (0,1)]
                    output.append({'view':row['id'],'tile':f'y{y}x{x}','xyxy':box,
                                   'dreamsim':distance,'psnr_8bit':psnr,
                                   'reference_gradient_mae':float(np.mean(errors))})
    result={'protocol':'fixed3x3-v1','quantization':'Saved8bit PNGs; distinct from float-image full-view metrics',
            'dreamsim':'0.2.1 open_clip_vitb32; standard preprocess applied independently to each crop',
            'scope':'Same tiles across arms; compare treatment differences, not tile versus full score levels. No causal or human failure labels.',
            'rows':output}
    with (a.evaluation/'fixed_regions.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)

if __name__=='__main__':main()
