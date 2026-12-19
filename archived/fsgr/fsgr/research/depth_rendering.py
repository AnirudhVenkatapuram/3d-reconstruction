"""Separate expected-depth branch with explicit parameter-gradient routing.

Shape freezing follows a principle in DNGaussian, not its full hard/soft method.
Both separate modes leave native projected-mean density statistics photometric.
"""
import torch


def geometric_inputs(parameters, mode):
    if mode not in ('separate_all', 'separate_shape_frozen'):
        raise ValueError('Expected a declared separate depth-gradient mode')
    freeze_shape = mode == 'separate_shape_frozen'
    quats = parameters['quats'].detach() if freeze_shape else parameters['quats']
    scales = parameters['scales'].detach() if freeze_shape else parameters['scales']
    return dict(means=parameters['means'], quats=quats, scales=scales.exp(),
                opacities=parameters['opacities'].sigmoid().squeeze(-1))


def render_depth_prior(model, camera):
    from gsplat import rasterization
    from nerfstudio.models.splatfacto import get_viewmat
    if model.config.camera_optimizer.mode != 'off' or model.crop_box is not None:
        raise ValueError('Separate depth control requires fixed cameras and no crop')
    inputs = geometric_inputs(model.gauss_params, model.config.depth_gradient_mode)
    # The native render has already restored camera intrinsics after its
    # progressive resolution change. Reproduce that scale without mutating it.
    intrinsic = camera.get_intrinsics_matrices().to(model.means.device).clone()
    intrinsic[:, :2] /= model._get_downscale_factor()
    height, width = model.last_size
    render, alpha, _ = rasterization(**inputs,
        colors=torch.zeros_like(inputs['means']),
        viewmats=get_viewmat(camera.camera_to_worlds), Ks=intrinsic,
        width=width, height=height, packed=False, near_plane=.01, far_plane=1e10,
        render_mode='RGB+ED', sh_degree=None, sparse_grad=False, absgrad=False,
        rasterize_mode=model.config.rasterize_mode)
    depth = render[..., 3:4]
    return torch.where(alpha > 0, depth, depth.detach().max()).squeeze(0)
