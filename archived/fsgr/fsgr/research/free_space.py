"""Experimental training-ray empty-space prior; inspired by occlusion regularization."""
import torch


def sample_free_space(depth, mask, camera_to_world, intrinsics, image_size,
                      seed, count=16, maximum_fraction=.25, near=.01):
    """Sample observed training rays before a conservative fraction of teacher depth."""
    if not 0<maximum_fraction<1 or count<1:raise ValueError('Invalid free-space sampling settings')
    height,width=depth.shape
    valid=mask.bool()&torch.isfinite(depth)&(maximum_fraction*depth>near)
    candidates=torch.where(valid.flatten())[0]
    if not len(candidates):return None
    generator=torch.Generator(device=depth.device).manual_seed(seed)
    chosen=candidates[torch.randint(len(candidates),(count,),generator=generator,device=depth.device)]
    y=chosen.div(width,rounding_mode='floor');x=chosen.remainder(width)
    z=near+torch.rand(count,device=depth.device,generator=generator)*(maximum_fraction*depth.flatten()[chosen]-near)
    source_height,source_width=image_size
    fx,cx=intrinsics[0,0]*width/source_width,intrinsics[0,2]*width/source_width
    fy,cy=intrinsics[1,1]*height/source_height,intrinsics[1,2]*height/source_height
    rays=torch.stack(((x+.5-cx)/fx,-(y+.5-cy)/fy,-torch.ones_like(z)),-1)
    points=(rays*z[:,None])@camera_to_world[:3,:3].T+camera_to_world[:3,3]
    return points.detach(),dict(pixel_x=x,pixel_y=y,camera_z=z,
        upper_depth=maximum_fraction*depth.flatten()[chosen],valid_pixels=int(len(candidates)))


def gaussian_empty_space_loss(parameters, points, freeze_shape=True):
    """Sum unnormalized Gaussian opacity-density at sampled empty locations.

    This is a volumetric surrogate, not the native 2D alpha-compositing model.
    Shape detachment applies only to this objective; native RGB gradients remain.
    """
    if points.ndim!=2 or points.shape[-1]!=3 or not len(points):raise ValueError('Need S,3 free-space samples')
    means=parameters['means']
    scales=parameters['scales'].detach() if freeze_shape else parameters['scales']
    quats=parameters['quats'].detach() if freeze_shape else parameters['quats']
    q=quats/quats.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    vector=-q[:,None,1:];weight=q[:,None,:1]
    delta=points.detach()[None]-means[:,None]
    vector=vector.expand_as(delta)
    cross=2*torch.cross(vector,delta,dim=-1)
    local=delta+weight*cross+torch.cross(vector,cross,dim=-1)
    normalized=(local*torch.exp(-scales.clamp(-20,10))[:,None]).clamp(-12,12)
    distance=normalized.square().sum(-1).clamp(max=80)
    density=torch.exp(-.5*distance)*parameters['opacities'].sigmoid()
    loss=density.sum(0).mean()
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite free-space density prior')
    return loss
