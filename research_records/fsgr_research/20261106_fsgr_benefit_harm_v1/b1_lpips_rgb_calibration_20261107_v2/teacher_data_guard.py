"""Candidate fitting-data and lazy-teacher guard; no launch/training."""
from pathlib import Path
import types
import torch

def install_teacher_data_guard(trainer,arm,sources,*,rng_state,restore_rng,state_digest):
    if arm not in ('C00','C10','C01','C11','CS'):raise ValueError('feature arm required')
    model=trainer.pipeline.model;cfg=model.config;dm=trainer.pipeline.datamanager
    if getattr(model, '_vggt', None) is not None:
        raise RuntimeError('preloaded teacher has no verified weight identity')
    names=[Path(x).stem for x in dm.train_dataset.image_filenames]
    if len(set(names))!=len(names) or set(names)!=set(sources['train_stems']):raise RuntimeError('actual fitting cameras differ from locked split')
    if (not cfg.enable_perceptual_loss or cfg.beta!=1e-5 or cfg.perceptual_target_source!='matched_gt' or cfg.perceptual_token_layer!=-1 or cfg.perceptual_render_size!=518 or cfg.perceptual_every_n_steps!=1 or str(cfg.vggt_checkpoint)!=str(sources['teacher_checkpoint']) or str(cfg.feature_cache_dir)!=str(sources['feature_cache_dir'])):
        raise RuntimeError('unverified feature teacher configuration')
    orig_teacher=model._maybe_load_vggt;orig_tokens=model._render_perceptual_tokens;orig_loss=model.get_loss_dict
    current={'target':None,'predicted_live':False}
    def teacher(_model):
        before=rng_state();before_hash=state_digest(before)
        try:result=orig_teacher()
        finally:restore_rng(before)
        if state_digest(rng_state())!=before_hash:raise RuntimeError('teacher load changed training RNG')
        if result is None or result.training or any(p.requires_grad or p.grad is not None for p in result.parameters()):
            raise RuntimeError('teacher must exist, be frozen, and be in eval mode')
        return result
    def tokens(_model,image):
        out=orig_tokens(image)
        if not isinstance(out,torch.Tensor):raise RuntimeError('missing teacher tokens')
        if not torch.is_grad_enabled():current['target']=image.detach().clone()
        elif image.requires_grad:
            if not out.requires_grad:raise RuntimeError('feature path detached from predicted RGB')
            current['predicted_live']=True
        return out
    def losses(_model,outputs,batch,metrics_dict=None):
        # Fail before invoking the original loss: it may execute the teacher.
        if not _model.training:
            raise RuntimeError('feature loss is restricted to fitting mode')
        stem=getattr(_model,'_last_stem',None);guide=getattr(_model,'_last_guide',None)
        if stem not in set(names) or guide is None or getattr(guide,'tokens',None) is None:
            raise RuntimeError('verified fitting feature cache guide missing')
        idx=batch.get('image_idx')
        if isinstance(idx,torch.Tensor):
            if idx.numel()!=1:raise RuntimeError('batch image index must be scalar')
            idx=idx.item()
        if type(idx) is not int or idx<0 or idx>=len(names) or names[idx]!=stem:
            raise RuntimeError('fitting camera and batch identity differ')
        current['target']=None;current['predicted_live']=False
        result=orig_loss(outputs,batch,metrics_dict)
        feature=result.get('perceptual_vggt')
        if not isinstance(feature,torch.Tensor) or not feature.requires_grad or not torch.isfinite(feature).all():raise RuntimeError('live feature scalar absent or nonfinite')
        stem=getattr(_model,'_last_stem',None);guide=getattr(_model,'_last_guide',None)
        if stem not in set(names) or guide is None or getattr(guide,'tokens',None) is None:raise RuntimeError('verified fitting feature cache guide missing')
        gt=_model.composite_with_background(_model.get_gt_img(batch['image']),outputs['background'])
        if 'mask' in batch:gt=gt*_model._downscale_if_required(batch['mask']).to(gt)
        if current['target'] is None or not torch.equal(current['target'],gt) or not current['predicted_live']:
            raise RuntimeError('matched-GT target or live rendered teacher path absent')
        return result
    model._maybe_load_vggt=types.MethodType(teacher,model)
    model._render_perceptual_tokens=types.MethodType(tokens,model)
    model.get_loss_dict=types.MethodType(losses,model)
    return {'feature_arm':arm,'train_stems':len(names),'teacher_path':str(sources['teacher_checkpoint']),'status':'installed_not_gpu_verified'}
