"""Candidate A/T/FA strategy binding for paused mock/real trainer setup.

No auto-install and no training permission. Called only after restored-state
verification, before the worker's unconditional train_iteration stop.
"""
import json,types
from pathlib import Path
import numpy as np
import torch
from map_candidate import priority_for_arm,sha


def install_map_control(trainer,arm,sources,resolve_camera_stem,strategy_factory):
    if arm not in ('A','T','FA') or not callable(resolve_camera_stem) or not callable(strategy_factory):
        raise ValueError('map arm, camera resolver and strategy factory required')
    model=trainer.pipeline.model
    if arm=='FA':
        cfg=model.config
        if not cfg.enable_perceptual_loss or cfg.beta!=1e-5 or cfg.perceptual_target_source!='matched_gt':
            raise RuntimeError('FA requires live matched-GT feature configuration')
        if str(cfg.vggt_checkpoint)!=str(sources['teacher_checkpoint']) or str(cfg.feature_cache_dir)!=str(sources['feature_cache_dir']):
            raise RuntimeError('FA teacher/cache identity mismatch')
    attention_dir=Path(sources['attention_dir']); prov=json.loads((attention_dir/'provenance.json').read_text())
    if sha(attention_dir/'provenance.json')!=sources['provenance_sha']:raise RuntimeError('attention provenance changed')
    expected=prov['cache_sha256']; train=set(sources['train_stems'])
    if not train or not all(s+'.npz' in expected for s in train):raise RuntimeError('incomplete attention hash list')
    names=[Path(x).stem for x in trainer.pipeline.datamanager.train_dataset.image_filenames]
    if len(set(names))!=len(names) or set(names)!=train:raise RuntimeError('actual fitting cameras differ from locked split')
    if not getattr(model.strategy,'absgrad',False):raise RuntimeError('native absgrad expected')
    # Historical paired runner copies native strategy attributes and initializes
    # only saliency statistics after complete restore. Fail rather than overwrite.
    state=model.strategy_state
    if any(key in state for key in ('saliency_sum','saliency_count')):raise RuntimeError('unexpected existing saliency state')
    new_strategy=strategy_factory(**vars(model.strategy),saliency_lambda=.25)
    if not getattr(new_strategy,'absgrad',False):raise RuntimeError('strategy factory changed absgrad')
    original_outputs=model.get_outputs; original_loss=model.get_loss_dict
    current={'stem':None};cache={}
    def outputs(_model,camera):
        if not _model.training:
            current['stem']=None
            return original_outputs(camera)
        stem=resolve_camera_stem(camera)
        if stem not in train:raise RuntimeError('camera stem is not in fitting split')
        current['stem']=stem
        result=original_outputs(camera)
        if arm=='FA' and getattr(_model,'_last_stem',None)!=stem:
            raise RuntimeError('map and feature camera identities differ')
        return result
    def losses(_model,outputs,batch,metrics_dict=None):
        stem=current['stem']
        if not _model.training or stem not in train:
            raise RuntimeError('map loss restricted to verified fitting camera')
        idx=batch.get('image_idx')
        if isinstance(idx,torch.Tensor):
            if idx.numel()!=1:raise RuntimeError('batch image index must be scalar')
            idx=idx.item()
        if type(idx) is not int or idx<0 or idx>=len(names) or names[idx]!=stem:
            raise RuntimeError('map camera and batch identity differ')
        value=original_loss(outputs,batch,metrics_dict)
        if stem not in cache:
            path=attention_dir/(stem+'.npz')
            if sha(path)!=expected[stem+'.npz']:raise RuntimeError('attention map bytes changed')
            with np.load(path,allow_pickle=False) as z: data=np.asarray(z['saliency']).copy()
            cache[stem]=torch.from_numpy(data)
        gt=model.composite_with_background(model.get_gt_img(batch['image']),outputs['background'])
        rgb=outputs['rgb'].detach()
        if 'mask' in batch:
            mask=model._downscale_if_required(batch['mask']).to(rgb);gt=gt*mask;rgb=rgb*mask
        with torch.no_grad():
            priority,_,_=priority_for_arm(arm,cache[stem],rgb,gt,patch_grid=(37,37))
        if not isinstance(model.info,dict):raise RuntimeError('missing renderer info')
        model.info['saliency_map']=priority
        current['stem']=None
        return value
    model.strategy=new_strategy;state['saliency_sum']=None;state['saliency_count']=None
    model.get_outputs=types.MethodType(outputs,model);model.get_loss_dict=types.MethodType(losses,model)
    return dict(arm=arm,training_stems=len(train),saliency_lambda=.25,attention_provenance_sha256=sources['provenance_sha'])
