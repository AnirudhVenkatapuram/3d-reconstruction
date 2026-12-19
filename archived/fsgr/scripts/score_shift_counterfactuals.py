"""Localize a DreamSim change using diagnostic pixel swaps, never training."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from fsgr.research.shift_diagnostics import tile_boxes,replace_region

read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(path):
    import torch
    from dreamsim import dreamsim
    from scipy.ndimage import gaussian_filter
    from matplotlib import pyplot as plt
    p=read(path);out=Path(p['stage'])/'pixel_counterfactuals'
    if out.exists():raise RuntimeError('Preserve existing counterfactual metrics')
    for name,digest in p['input_sha256'].items():
        if sha(name)!=digest:raise RuntimeError('Pinned input changed')
    if sha(__file__)!=p['scripts']['score_shift_counterfactuals.py']:raise RuntimeError('Evaluator changed')
    if torch.cuda.get_device_name()!='NVIDIA RTX A6000':raise RuntimeError('Expected A6000')
    torch.set_num_threads(4);out.mkdir();(out/'images').mkdir()
    model,preprocess=dreamsim(pretrained=True,dreamsim_type='open_clip_vitb32',device='cuda',cache_dir='/scratch/qzf7nj/models/dreamsim')
    model.eval().requires_grad_(False)
    hashes={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()}
    if hashes!=p['dreamsim_parameter_sha256']:raise RuntimeError('DreamSim weights differ')
    regions={r['stem']:r['box_xyxy_pixels'] for r in read(p['regions'])['regions']};rows=[]
    for pair in p['validation_pairs']:
        gt,a,s=[np.asarray(Image.open(pair[k]).convert('RGB')).copy() for k in ['gt','aligned','shifted']]
        if gt.shape!=a.shape or a.shape!=s.shape:raise RuntimeError('Pixel coordinates differ')
        stem=pair['stem'];h,w=a.shape[:2];boxes=tile_boxes(h,w)
        names=['aligned','shifted'];arrays=[a,s];metadata=[{},{}]
        for direction,base,donor in [('aligned_to_shifted',a,s),('shifted_to_aligned',s,a)]:
            for i,box in enumerate(boxes):
                names.append(direction+'_tile_'+str(i));arrays.append(replace_region(base,donor,box));metadata.append(dict(box=list(box),tile=i,direction=direction))
            for outside in [False,True]:
                names.append(direction+('_outside_roi' if outside else '_inside_roi'));arrays.append(replace_region(base,donor,regions[stem],outside=outside));metadata.append(dict(box=regions[stem],outside=outside,direction=direction))
        for sigma in [4.,12.]:
            al=gaussian_filter(a.astype(np.float32),sigma=(sigma,sigma,0));sl=gaussian_filter(s.astype(np.float32),sigma=(sigma,sigma,0))
            for name,v in [('shifted_low_aligned_high',sl+(a-al)),('aligned_low_shifted_high',al+(s-sl))]:
                names.append(name+'_sigma'+str(sigma));arrays.append(np.uint8(np.rint(np.clip(v,0,255))))
                metadata.append(dict(sigma_native_pixels=sigma,clipped_fraction=float(((v<0)|(v>255)).mean())))
        reference=preprocess(Image.fromarray(gt)).cuda();scores=[]
        with torch.no_grad():
            for first in range(0,len(arrays),8):
                batch=torch.cat([preprocess(Image.fromarray(x)) for x in arrays[first:first+8]]).cuda()
                value=model(reference.expand(batch.shape[0],-1,-1,-1),batch).reshape(-1)
                if len(value)!=batch.shape[0]:raise RuntimeError('Unexpected batched metric reduction')
                scores+=value.cpu().tolist()
        if abs(scores[0]-pair['aligned_dreamsim'])>2e-5 or abs(scores[1]-pair['shifted_dreamsim'])>2e-5:
            raise RuntimeError('Diagnostic metric does not reproduce original endpoints')
        variants=[]
        for name,score,array,meta in zip(names,scores,arrays,metadata):
            variants.append(dict(name=name,dreamsim=score,**meta))
            if stem=='image_000055' and '_tile_' not in name:Image.fromarray(array).save(out/'images'/f's{pair["seed"]}_{stem}_{name}.png')
        for direction,base_index in [('aligned_to_shifted',0),('shifted_to_aligned',1)]:
            selected=[v for v in variants if v.get('direction')==direction and 'tile' in v]
            gain=np.array([scores[base_index]-v['dreamsim'] for v in selected]).reshape(4,4)
            fig,ax=plt.subplots(figsize=(7,5));ax.imshow(gt);scale=max(float(np.abs(gain).max()),1e-6)
            ax.imshow(gain,cmap='coolwarm',vmin=-scale,vmax=scale,alpha=.6,extent=(0,w,h,0),interpolation='nearest')
            for i,box in enumerate(boxes):
                x0,y0,x1,y1=box;ax.text((x0+x1)/2,(y0+y1)/2,f'{gain.ravel()[i]:+.3f}',ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.75,edgecolor='none'))
            ax.set_title(f'seed{pair["seed"]}, {stem}, {direction}\nPositive: replacing this tile lowers DreamSim; effects are nonadditive');ax.axis('off');fig.tight_layout()
            fig.savefig(out/'images'/f's{pair["seed"]}_{stem}_{direction}_tile_gains.png',dpi=150);plt.close(fig)
        rows.append(dict(seed=pair['seed'],stem=stem,source=pair,variants=variants));print('SCORED',pair['seed'],stem,flush=True)
    result=dict(rows=rows,original_pairs=15,diagnostic_variants_per_pair=len(names),model_parameter_sha256=hashes,plan_sha256=sha(path),
        scope='Post-hoc image-metric localization, not a physical rendering or causal training intervention',
        reporting_test_scored=False,human_importance_claim=False,additive_tile_attribution_claim=False)
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print('COMPLETE_PIXEL_DIAGNOSTICS',len(rows),len(names),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--plan',type=Path,required=True);run(a.parse_args().plan)
