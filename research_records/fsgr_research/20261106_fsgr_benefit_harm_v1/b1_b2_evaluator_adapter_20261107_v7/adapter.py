#!/usr/bin/env python3
"""Prospective B2 evaluator; source is permanently execution-disabled in v1."""
import hashlib, importlib.metadata, json, math, os, sys
from pathlib import Path

# Release requires a new, independently reviewed version; never flip this file in place.
EXECUTION_BLOCKED = True
METRICS=('psnr','ssim','lpips','dreamsim')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write_event(f,obj):
    f.write(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def check_item(entry):
    if not isinstance(entry,dict) or not isinstance(entry.get('sha256'),str) or len(entry['sha256'])!=64 or not entry.get('path'):
        raise ValueError('unresolved file lock')
    if sha(entry['path'])!=entry['sha256']:raise ValueError('file hash mismatch')
def validate_metadata(s):
    if s.get('phase')!='B2' or s.get('split')!='validation' or s.get('target_optimization') is not False or s.get('reporting_test_access') is not False:raise ValueError('invalid scope')
    if not isinstance(s.get('row_id'),str) or not s['row_id']:raise ValueError('missing row')
    if type(s.get('final_step')) is not int or s.get('final_step')<0 or s.get('final_step')!=s.get('prespecified_final_step'):raise ValueError('final step')
    required=('checkpoint','config','validation_manifest','train_manifest','teacher_manifest','train_receipt','teacher_receipt','release_receipt','dreamsim_weights','lpips_weights','eval_source','dreamsim_source','protocol')
    for key in required:
        e=s.get('files',{}).get(key)
        if not isinstance(e,dict) or not e.get('path') or not isinstance(e.get('sha256'),str) or len(e['sha256'])!=64:raise ValueError('unresolved '+key)
    for group,keys in (('float',('torch','torchmetrics','Pillow','nerfstudio')),('dreamsim',('torch','dreamsim','Pillow'))):
        for key in keys:
            if not s.get('versions',{}).get(group,{}).get(key):raise ValueError('unresolved version '+group+':'+key)
    for key in ('lpips_state_sha256','dreamsim_state_sha256'):
        d=s.get(key)
        if not isinstance(d,dict) or not d or any(not isinstance(v,str) or len(v)!=64 for v in d.values()):raise ValueError('unresolved '+key)
    if s.get('dreamsim_type')!='open_clip_vitb32':raise ValueError('DreamSim protocol')

def preflight(s,environment):
    validate_metadata(s)
    for e in s['files'].values():check_item(e)
    for name,version in s['versions'][environment].items():
        if importlib.metadata.version(name)!=version:raise ValueError('package version '+name)
    receipts={k:json.loads(Path(s['files'][k]['path']).read_text()) for k in ('release_receipt','train_receipt','teacher_receipt')}
    release=receipts['release_receipt']
    if release.get('status')!='B2_SCORING_RELEASED' or release.get('row_id')!=s['row_id'] or release.get('spec_sha256')!=s['spec_sha256']:
        raise ValueError('unverified release')
    lists={k:json.loads(Path(s['files'][k]['path']).read_text()) for k in ('validation_manifest','train_manifest','teacher_manifest')}
    groups={}
    for k,items in lists.items():
        if not isinstance(items,list) or not items:raise ValueError('empty '+k)
        ids=[]; hashes=[]
        for v in items:
            if not isinstance(v.get('id'),str) or not v['id'] or not isinstance(v.get('sha256'),str) or len(v['sha256'])!=64:raise ValueError('bad view')
            ids.append(v['id']);hashes.append(v['sha256'])
            if k=='validation_manifest':check_item(v)
        if len(ids)!=len(set(ids)):raise ValueError('duplicate IDs')
        groups[k]=(set(ids),set(hashes))
    for k in ('train','teacher'):
        manifest=k+'_manifest';r=receipts[k+'_receipt']
        if r.get('status')!='VERIFIED' or r.get('row_id')!=s['row_id'] or r.get('manifest_sha256')!=s['files'][manifest]['sha256']:raise ValueError('unbound exposure receipt')
        if groups[manifest][0]&groups['validation_manifest'][0] or groups[manifest][1]&groups['validation_manifest'][1]:raise ValueError('validation exposure')
    return lists['validation_manifest']

def state_hashes(model):
    return {k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()}

def _eval_setup_scoped(s, eval_setup, configure):
    import threading
    import eval_hook
    import teacher_attest
    if threading.current_thread() is not threading.main_thread() or threading.active_count()!=1:
        raise RuntimeError('evaluator hook requires isolated single-thread worker')
    arm=s.get('arm')
    if arm not in ('N','Z','C00','C10','C01','C11'): raise RuntimeError('unknown B2 arm')
    expected_teacher=arm.startswith('C')
    checkpoint=s['files']['checkpoint']
    with eval_hook._eval_hook(checkpoint['path'],checkpoint['sha256'],s['final_step'],
            lambda teacher,model:teacher_attest.verify(teacher,dict(s,actual_teacher_configured_alias=str(model.config.vggt_checkpoint))), expected_teacher=expected_teacher) as receipt:
        result=eval_setup(Path(s['files']['config']['path']),test_mode='val',update_config_callback=configure)
    if len(receipt)!=1: raise RuntimeError('evaluator restore receipt missing')
    return result

def eval_setup_scoped(s, eval_setup, configure):
    raise RuntimeError('NOT RELEASED: evaluator hook entry disabled')

def render_float_metrics(s,views,out,emit):
    if EXECUTION_BLOCKED: raise RuntimeError('NOT RELEASED: float renderer disabled')
    # Adapted from validate_depth_control.py main; executes only in a future reviewed version.
    import numpy as np, torch
    from PIL import Image
    from nerfstudio.utils.eval_utils import eval_setup
    from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    if torch.cuda.get_device_name()!='NVIDIA RTX A6000':raise ValueError('wrong GPU')
    # The trusted config is checked before deserialization and again before setup.
    import yaml
    check_item(s['files']['config']);check_item(s['files']['checkpoint'])
    config_probe=yaml.load(Path(s['files']['config']['path']).read_text(),Loader=yaml.Loader)
    expected_path=(config_probe.get_checkpoint_dir()/f"step-{s['final_step']:09d}.ckpt").resolve()
    if expected_path != Path(s['files']['checkpoint']['path']).resolve() or sha(expected_path)!=s['files']['checkpoint']['sha256']:
        raise ValueError('checkpoint location/hash before setup')
    check_item(s['files']['config']);check_item(s['files']['checkpoint'])
    def configure(config):
        import eval_authority
        eval_authority.verify_config(config,s)
        config.load_step=s['final_step'];return config
    loaded_config,pipeline,checkpoint,step=eval_setup_scoped(s,eval_setup,configure)
    if step!=s['final_step'] or sha(checkpoint)!=s['files']['checkpoint']['sha256']:raise ValueError('loaded checkpoint mismatch')
    pipeline.eval();pipeline.requires_grad_(False)
    import eval_guard, eval_authority, eval_integrity, teacher_attest
    authority=eval_authority.verify_config(loaded_config,s)
    expected_model=eval_authority.model_class(authority)
    expected_teacher=type(pipeline.model._vggt) if s['arm'].startswith('C') else None
    # The teacher callback independently verifies the exact pinned VGGT class.
    with eval_guard._eval_only(pipeline,expected_model_class=expected_model,expected_teacher_class=expected_teacher,
            verified_teacher=lambda teacher:teacher_attest.verify(teacher,dict(s,actual_teacher_configured_alias=str(pipeline.model.config.vggt_checkpoint))),state_digest=lambda:eval_integrity.state(pipeline),
            camera_digest=eval_integrity.camera):
        model=pipeline.model;dm=pipeline.datamanager
        names=list(dm.eval_dataset.image_filenames)
        expected={str(Path(v['path']).resolve()):v for v in views}
        if len(expected)!=len(views) or len(names)!=len(views) or {str(Path(n).resolve()) for n in names}!=set(expected):raise ValueError('dataset identity')
        lpips=LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).to(pipeline.device).eval().requires_grad_(False)
        if state_hashes(lpips)!=s['lpips_state_sha256']:raise ValueError('LPIPS parameter mismatch')
        rows=[];seen=set()
        with torch.no_grad():
            for index,(camera,batch) in enumerate(dm.fixed_indices_eval_dataloader):
                source=Path(names[int(batch.get('image_idx',index))]); v=expected[str(source.resolve())]
                if v['id'] in seen:raise ValueError('duplicate view')
                seen.add(v['id']);emit({'event':'FLOAT_VIEW_START','id':v['id']});check_item(v)
                rgb=model.get_outputs_for_camera(camera.to(pipeline.device))['rgb'].float().clamp(0,1);gt=batch['image'].to(rgb)
                canonical=torch.from_numpy(np.asarray(Image.open(source).convert('RGB')).copy()).to(rgb)/255
                if gt.shape!=canonical.shape or not torch.allclose(gt,canonical,atol=1e-7,rtol=0):raise ValueError('ground truth differs')
                a,b=rgb.permute(2,0,1)[None],gt.permute(2,0,1)[None];lpips.reset()
                scores={'psnr':float(peak_signal_noise_ratio(a,b,data_range=1.)),'ssim':float(structural_similarity_index_measure(a,b,data_range=1.)),'lpips':float(lpips(a,b))}
                if not all(math.isfinite(x) for x in scores.values()):raise ValueError('nonfinite metric')
                # Safe indexed output names, not untrusted view IDs.
                paths=[]
                for kind,tensor in (('gt',gt),('pred',rgb)):
                    p=out/(f'{index:06d}_{kind}.png')
                    with p.open('xb') as f:Image.fromarray((tensor.cpu().numpy()*255).round().astype(np.uint8)).save(f,format='PNG');f.flush();os.fsync(f.fileno())
                    paths.append({'path':str(p),'sha256':sha(p)})
                row={'id':v['id'],'metrics':scores,'gt':paths[0],'pred':paths[1]}
                rows.append(row);emit({'event':'FLOAT_ROW','row':row})
        if seen!={v['id'] for v in views}:raise ValueError('missing view')
        return rows

def score_dreamsim(s,rows,emit):
    # Adapted from paper1_v2_dreamsim.py main, with pre-scoring state check.
    import torch
    from PIL import Image
    from dreamsim import dreamsim
    model,preprocess=dreamsim(pretrained=True,dreamsim_type='open_clip_vitb32',device='cuda',cache_dir=s['dreamsim_cache'])
    model.eval().requires_grad_(False)
    if state_hashes(model)!=s['dreamsim_state_sha256'] or repr(preprocess)!=s['dreamsim_preprocess_repr']:raise ValueError('DreamSim identity')
    for row in rows:
        emit({'event':'DREAMSIM_VIEW_START','id':row['id']})
        check_item(row['gt']);check_item(row['pred'])
        with Image.open(row['gt']['path']) as g,Image.open(row['pred']['path']) as p:
            if g.size!=p.size:raise ValueError('pair dimensions')
            with torch.no_grad():value=float(model(preprocess(g.convert('RGB')).to('cuda'),preprocess(p.convert('RGB')).to('cuda')).item())
        if not math.isfinite(value):raise ValueError('nonfinite DreamSim')
        row['metrics']['dreamsim']=value
        emit({'event':'COMPLETE_ROW','row':row})
    return rows

def execute(spec_path, receipt_sha256, output_dir):
    # This candidate cannot be called even directly until a new source version is reviewed.
    if EXECUTION_BLOCKED:raise RuntimeError('NOT RELEASED: immutable v2 execution gate')
    spec_path=Path(spec_path);raw=spec_path.read_bytes();s=json.loads(raw)
    if not receipt_sha256 or sha(s['files']['release_receipt']['path'])!=receipt_sha256:raise ValueError('independently pinned release required')
    s['spec_sha256']=hashlib.sha256(raw).hexdigest()
    output_dir=Path(output_dir);output_dir.mkdir(parents=False,exist_ok=False)
    with (output_dir/'events.jsonl').open('x') as journal:
        try:
            write_event(journal,{'event':'START','spec_sha256':s['spec_sha256']})
            views=preflight(s);rows=render_float_metrics(s,views,output_dir)
            for r in rows:write_event(journal,{'event':'FLOAT_ROW','row':r})
            score_dreamsim(s,rows)
            for r in rows:write_event(journal,{'event':'COMPLETE_ROW','row':r})
            write_event(journal,{'event':'END','status':'PASS','count':len(rows)})
        except Exception as exc:
            write_event(journal,{'event':'END','status':'ERROR','type':type(exc).__name__,'error':str(exc)})
            raise

def main():
    if EXECUTION_BLOCKED:raise SystemExit('NOT RELEASED: immutable v2 execution gate')
    raise SystemExit('NOT RELEASED: separate-environment orchestration and trusted release verification required')
if __name__=='__main__':main()
