"""Isolated map placement candidate; not hooked into the paused worker."""
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from frozen_attention_priority import attention_error_priority

def priority_for_arm(arm, cached_attention, predicted_rgb, target_rgb, *, patch_grid=(37,37)):
    if arm not in ('A','T','FA'): raise ValueError('map is not enabled for arm')
    if not isinstance(cached_attention,torch.Tensor) or cached_attention.ndim!=2 or not cached_attention.is_floating_point() or cached_attention.numel()==0:
        raise ValueError('attention must be a 2-D floating tensor')
    if not isinstance(predicted_rgb,torch.Tensor) or predicted_rgb.ndim!=3 or predicted_rgb.shape[-1]!=3 or target_rgb.shape!=predicted_rgb.shape:
        raise ValueError('expected aligned H,W,3 RGB')
    if not torch.isfinite(cached_attention).all() or (cached_attention<0).any() or (cached_attention>1).any():
        raise ValueError('invalid attention values')
    h,w=predicted_rgb.shape[:2]
    if min(h,w)<1: raise ValueError('empty RGB image')
    # Contract: caller supplies matching cached image crop and already-composited,
    # already-masked RGB. Resize to final image, then shift before error weighting.
    aligned=F.interpolate(cached_attention.detach().to(device=predicted_rgb.device,dtype=torch.float32)[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0]
    attention=torch.roll(aligned,(h//2,w//2),(0,1)) if arm=='T' else aligned
    priority,diagnostics=attention_error_priority(attention,predicted_rgb,target_rgb,mode='attention_error',patch_grid=patch_grid)
    if priority.shape!=(h,w) or priority.requires_grad: raise RuntimeError('invalid detached priority')
    diagnostics.update(shift_pixels=[h//2,w//2] if arm=='T' else [0,0],final_image_shape=[h,w],shift_before_error_weighting=True)
    return priority,attention,diagnostics

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def verify_teacher_cache(entries,train_stems,heldout_stems,teacher_path,teacher_sha256):
    """Check caller-supplied frozen identities/exposure; not proof of cache provenance."""
    train=set(train_stems); heldout=set(heldout_stems)
    if not train or not heldout or train & heldout: raise ValueError('invalid disjoint view split')
    if set(entries)!=train: raise ValueError('cache coverage must exactly match training set')
    if sha(teacher_path)!=teacher_sha256: raise RuntimeError('teacher hash mismatch')
    for stem,entry in entries.items():
        if set(entry)!={'path','sha256','context_stems'}: raise ValueError('invalid cache entry')
        context=set(entry['context_stems'])
        if not context or not context<=train or stem not in context or context & heldout:
            raise ValueError('teacher context must include stem and only training views')
        if sha(entry['path'])!=entry['sha256']: raise RuntimeError('cache hash mismatch')
    return True
