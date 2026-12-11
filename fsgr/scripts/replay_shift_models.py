"""Replay two attention placements on the same fixed final Gaussian field."""
import argparse,copy,hashlib,json
from pathlib import Path

read=lambda p:json.loads(Path(p).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(8*1024*1024):h.update(block)
    return h.hexdigest()


def run(phase_path,index):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import fsgr
    import nerfstudio.models.splatfacto as native
    from nerfstudio.utils.eval_utils import eval_setup
    from fsgr.feature_steered_strategy import sample_saliency_at_means2d
    from fsgr.research.attention_priority import attention_error_priority
    from fsgr.research.gaussian_dropout import mask_opacities
    from fsgr.research.paired_state import state_digest
    phase=read(phase_path)
    if sha(phase['base_plan'])!=phase['base_plan_sha256'] or sha(__file__)!=phase['script_sha256']:
        raise RuntimeError('Replay sources/plan changed')
    p=read(phase['base_plan']);task=p['models'][index];stage=Path(p['stage'])
    if not Path(fsgr.__file__).resolve().is_relative_to((stage/'source/python').resolve()):raise RuntimeError('Unexpected model source')
    for name,digest in p['source_sha256'].items():
        if sha(stage/'source'/name)!=digest:raise RuntimeError('Frozen model source changed')
    for name in ['config','checkpoint']:
        if sha(task[name])!=task[name+'_sha256']:raise RuntimeError('Model endpoint changed')
    if torch.cuda.get_device_name()!='NVIDIA RTX A6000':raise RuntimeError('A6000 required')
    torch.set_num_threads(4);out=stage/'replay'/f'seed{task["seed"]}_{task["label"]}'
    if out.exists():raise RuntimeError('Preserve replay')
    out.mkdir(parents=True);(out/'training').mkdir();(out/'projection').mkdir()
    def configure(c):c.load_step=29999;return c
    _,pipeline,checkpoint,step=eval_setup(Path(task['config']),test_mode='val',update_config_callback=configure)
    if step!=29999 or sha(checkpoint)!=task['checkpoint_sha256']:raise RuntimeError('Wrong model checkpoint')
    pipeline.eval();model=pipeline.model;model.step=29999
    before=state_digest(dict(model.gauss_params));dm=pipeline.datamanager
    val_names=[Path(x).stem for x in dm.eval_dataset.image_filenames]
    vi=val_names.index('image_000055');val_camera=dm.eval_dataset.cameras[vi:vi+1].to(pipeline.device)
    with torch.no_grad():probe=model.get_outputs_for_camera(copy.deepcopy(val_camera))['rgb'].clamp(0,1)
    source=Path(task['directory'])/'validation/pairs/pred_image_000055.png'
    saved=torch.from_numpy(np.asarray(Image.open(source).convert('RGB')).copy()).to(probe)/255
    max_difference=float((probe-saved).abs().max())
    if probe.shape!=saved.shape or max_difference>1/255+1e-5:raise RuntimeError('Replay does not reproduce saved endpoint')
    data=read(Path(p['pack'])/'transforms.json');frames={Path(f['file_path']).stem:f for f in data['frames']}
    names=[Path(x).stem for x in dm.train_dataset.image_filenames]
    if set(names)!=set(p['training_stems']):raise RuntimeError('Training camera exposure differs')
    center=lambda stem:np.asarray(frames[stem]['transform_matrix'])[:3,3]
    nearest=set(sorted(names,key=lambda stem:np.linalg.norm(center(stem)-center('image_000055')))[:6])
    n=model.num_points;device=model.means.device
    sums={key:torch.zeros(n,device=device) for key in ['aligned_all','shifted_all','aligned_near055','shifted_near055']}
    counts={key:torch.zeros(n,device=device) for key in ['all','near055']}
    original_render=native.rasterization;original_background=model._get_background_color;masking=False
    def renderer(*args,**kwargs):
        if masking:
            kwargs['opacities'],keep=mask_opacities(kwargs['opacities'],probability=.1,seed=task['seed'],step=29999,training=True)
            if keep is None or len(keep)!=n:raise RuntimeError('Replay mask indexing differs')
        return original_render(*args,**kwargs)
    native.rasterization=renderer;rows=[]
    def preview(tensor):
        if tensor.ndim==3:tensor=tensor.permute(2,0,1)[None]
        else:tensor=tensor[None,None]
        return F.interpolate(tensor.float(),size=(189,252),mode='bilinear',align_corners=False)[0].cpu().numpy().astype(np.float16)
    try:
        with torch.no_grad():
            for i,stem in enumerate(names):
                cam=dm.train_dataset.cameras[i:i+1].to(device)
                model._get_background_color=original_background;masking=False
                plain=model.get_outputs_for_camera(copy.deepcopy(cam))
                Image.fromarray(np.uint8(np.clip(plain['rgb'].cpu().numpy()*255,0,255))).save(out/'training'/(stem+'.png'))
                model._get_background_color=lambda:torch.full((3,),.5,device=device);masking=True
                current=model.get_outputs_for_camera(copy.deepcopy(cam));info=model.info;rgb=current['rgb']
                gt=torch.from_numpy(np.asarray(Image.open(Path(p['pack'])/frames[stem]['file_path']).convert('RGB')).copy()).to(device).float()/255
                if rgb.shape!=gt.shape:raise RuntimeError('Replay RGB and GT differ in coordinates')
                sel=info['radii']>0;ids=torch.where(sel)[1];xy=info['means2d'][sel]
                previews={};statistics={}
                for label,path in [('aligned',p['aligned_cache']),('shifted',p['shifted_cache'])]:
                    with np.load(Path(path)/(stem+'.npz')) as z:guide=torch.from_numpy(z['saliency'].astype(np.float32)).to(device)
                    priority,diag=attention_error_priority(guide,rgb,gt,mode='attention_error',patch_grid=(37,37))
                    sampled=sample_saliency_at_means2d(priority,xy,int(info['width']),int(info['height']))
                    sums[label+'_all'].index_add_(0,ids,sampled)
                    if stem in nearest:sums[label+'_near055'].index_add_(0,ids,sampled)
                    previews['priority_'+label]=preview(priority)
                    statistics[label]=dict(mean_sampled_priority=float(sampled.mean()),sampled_gaussians=len(ids),diagnostics=diag)
                counts['all'].index_add_(0,ids,torch.ones_like(ids,dtype=torch.float32))
                if stem in nearest:counts['near055'].index_add_(0,ids,torch.ones_like(ids,dtype=torch.float32))
                previews['masked_rgb']=preview(rgb);previews['absolute_error']=preview((rgb-gt).abs().mean(-1))
                np.savez_compressed(out/'training'/(stem+'_priority_replay.npz'),**previews)
                rows.append(dict(stem=stem,near055=stem in nearest,replay=statistics))
                if i%20==0:print('REPLAY',index,i,flush=True)
            native.rasterization=original_render;masking=False
            fields={}
            for key,total in sums.items():fields[key]=total/counts['near055' if 'near055' in key else 'all'].clamp_min(1)
            np.savez_compressed(out/'gaussian_priority_means.npz',**{k:v.cpu().numpy().astype(np.float16) for k,v in fields.items()},
                count_all=counts['all'].cpu().numpy(),count_near055=counts['near055'].cpu().numpy())
            for key,values in fields.items():
                def scalar_renderer(*args,**kwargs):
                    kwargs['colors']=values[:,None].expand(-1,3).contiguous();kwargs['sh_degree']=None
                    return original_render(*args,**kwargs)
                native.rasterization=scalar_renderer;model._get_background_color=lambda:torch.zeros(3,device=device)
                output=model.get_outputs_for_camera(copy.deepcopy(val_camera))
                mean=output['rgb'][...,0]/output['accumulation'][...,0].clamp_min(1e-6)
                np.savez_compressed(out/'projection'/('image_000055_'+key+'.npz'),mean_priority=mean.cpu().numpy(),accumulation=output['accumulation'].cpu().numpy())
                Image.fromarray(np.uint8(mean.clamp(0,1).cpu().numpy()*255)).save(out/'projection'/('image_000055_'+key+'.png'))
    finally:
        native.rasterization=original_render;model._get_background_color=original_background
    after=state_digest(dict(model.gauss_params))
    if before!=after:raise RuntimeError('Read-only replay mutated Gaussian parameters')
    result=dict(task=task,rows=rows,training_cameras=85,nearest055=sorted(nearest),gaussians=n,
        original_validation_render_max_abs_difference=max_difference,gaussian_parameters_unchanged=True,
        replay='Final-checkpoint replay with fixed gray background and deterministic p0.1 mask at29999; not original historical ADC priorities',
        projection='Alpha-normalized Gaussian contribution-weighted mean of training-camera priorities in final field; not a teacher map on held-out RGB',
        reporting_test_scored=False,plan_sha256=sha(phase_path))
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print('REPLAY_COMPLETE',index,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--plan',type=Path,required=True);a.add_argument('--task',type=int,required=True);args=a.parse_args();run(args.plan,args.task)
