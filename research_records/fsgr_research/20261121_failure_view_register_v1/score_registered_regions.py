"""Secondary fixed-ROI analysis; scores all cases, never selects a winner for fitting."""
import json,hashlib,math,importlib.metadata
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from dreamsim import dreamsim
ROOT=Path(__file__).resolve().parent
STUDY=ROOT.parent/'20261121_t02_t04_refinement_v1'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    for path,digest in json.loads((ROOT/'ANALYSIS_LOCK.json').read_text())['files'].items():
        if sha(path)!=digest:raise RuntimeError('ROI analysis source changed '+path)
    assert importlib.metadata.version('dreamsim')=='0.2.1'
    assert torch.cuda.get_device_name()=='NVIDIA RTX A6000'
    register=json.loads((ROOT/'REGIONS.json').read_text())
    spec=json.loads((STUDY/'SPEC.json').read_text())
    audit=json.loads((STUDY/'ENDPOINT_AUDIT.json').read_text())
    statuses={r['task_id']:r['status'] for r in audit['rows']}
    model,pre=dreamsim(pretrained=True,dreamsim_type='open_clip_vitb32',device='cuda',cache_dir='/scratch/qzf7nj/models/dreamsim')
    model.eval().requires_grad_(False);results=[];gaps=[]
    with torch.no_grad():
        for row in spec['rows']:
            if statuses[row['task_id']]!='PASS_ENDPOINT':
                gaps.append({'task':row['task_id'],'status':statuses[row['task_id']]});continue
            path=Path(spec['output_root'])/'fits'/row['task_id']/'evaluation/float_rows.json'
            images={v['id']:v for v in json.loads(path.read_text())}
            for region in register['regions']:
                if region['scene']!=row['capture']:continue
                pair=images[region['view']]
                if sha(pair['gt'])!=region['gt_sha256']:raise RuntimeError('reference image identity mismatch')
                a=Image.open(pair['pred']).convert('RGB');b=Image.open(pair['gt']).convert('RGB')
                if a.size!=(region['image_width'],region['image_height']) or a.size!=b.size:raise RuntimeError('image dimensions')
                box=region['roi_pixel_xyxy'];aa,bb=a.crop(box),b.crop(box)
                distance=float(model(pre(aa).to('cuda'),pre(bb).to('cuda')).item())
                ap=np.asarray(aa,dtype=np.float32)/255;bp=np.asarray(bb,dtype=np.float32)/255
                mse=float(np.mean((ap-bp)**2));psnr=-10*math.log10(max(mse,1e-12))
                gradient=float(np.mean([np.mean(np.abs(np.diff(ap,axis=d)-np.diff(bp,axis=d))) for d in (0,1)]))
                full=np.mean(np.abs(np.asarray(a,dtype=np.float32)-np.asarray(b,dtype=np.float32)),axis=-1)/255
                mask=np.ones(full.shape,dtype=bool);mask[box[1]:box[3],box[0]:box[2]]=False
                outside=float(full[mask].mean()) if mask.any() else None
                results.append({'task':row['task_id'],'scene':row['capture'],'seed':row['seed'],
                    'component':row['component'],'view':region['view'],'region_id':region['region_id'],
                    'symptom_tag':region['symptom_tag'],'dreamsim':distance,'psnr_8bit':psnr,
                    'reference_gradient_mae':gradient,'outside_roi_mae':outside})
    baseline={(x['region_id'],x['seed']):x for x in results if x['component']=='abs_native'}
    for item in results:
        ref=baseline.get((item['region_id'],item['seed']))
        if ref:
            item['minus_abs_native']={k:item[k]-ref[k] for k in ('dreamsim','psnr_8bit','reference_gradient_mae','outside_roi_mae') if item[k] is not None and ref[k] is not None}
    result={'status':'ALL_COMPONENT_REGIONS_SCORED' if not gaps else 'PARTIAL_WITH_GAPS',
            'register_sha256':sha(ROOT/'REGIONS.json'),'endpoint_audit_sha256':sha(STUDY/'ENDPOINT_AUDIT.json'),
            'rows':results,'gaps':gaps,'limits':register['limits'],
            'interpretation':'AI symptom labels; secondary baseline-selected discovery. Score changes do not establish failure removal or correct geometry. Crop and full-view levels differ.'}
    with (ROOT/'REGION_RESULTS.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
