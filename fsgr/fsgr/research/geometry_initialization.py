"""Native-capacity controls using training-derived point geometry at initialization."""
import hashlib
import numpy as np
import torch


def parameter_hashes(model):
    return {key:hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for key,value in model.gauss_params.items()}


def initialize_from_training_points(model, xyz, rgb, seed, use_colors=False):
    count=len(model.means)
    if len(xyz)<count or len(rgb)!=len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Need enough finite training-derived points at the native primitive count')
    selected=np.random.default_rng(seed).choice(len(xyz),count,replace=False)
    before=parameter_hashes(model)
    with torch.no_grad():
        model.means.copy_(torch.as_tensor(xyz[selected],device=model.means.device,dtype=model.means.dtype))
        distances,_=model.k_nearest_sklearn(model.means.detach(),3)
        mean_distance=torch.as_tensor(distances,device=model.scales.device,dtype=model.scales.dtype).mean(-1,keepdim=True)
        model.scales.copy_(mean_distance.clamp_min(1e-7).log().repeat(1,3))
        if use_colors:
            from nerfstudio.models.splatfacto import RGB2SH
            if model.config.sh_degree<=0:raise ValueError('Color-init control requires native SH coefficients')
            color=torch.as_tensor(rgb[selected],device=model.features_dc.device,dtype=model.features_dc.dtype)/255
            model.features_dc.copy_(RGB2SH(color))
    after=parameter_hashes(model)
    changed={key for key in before if before[key]!=after[key]}
    allowed={'means','scales','features_dc'} if use_colors else {'means','scales'}
    if not changed<=allowed or not {'means','scales'}<=changed:
        raise RuntimeError('Initialization changed an undeclared Gaussian parameter group')
    return dict(native_parameter_sha256=before,initialized_parameter_sha256=after,
        changed_groups=sorted(changed),initial_count=count,source_points=len(xyz),
        selected_indices_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),seed=seed,use_colors=use_colors)
