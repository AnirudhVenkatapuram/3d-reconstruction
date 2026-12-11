"""Experimental camera-proximity scores; empty-space radii are heuristic priors."""
import torch


def normalized_camera_distance(means, camera_centers, depth_scales, chunk_size=32768):
    if means.ndim!=2 or means.shape[-1]!=3 or camera_centers.ndim!=2 or camera_centers.shape[-1]!=3:
        raise ValueError('Expected N,3 points and C,3 cameras')
    if len(camera_centers)!=len(depth_scales) or not len(camera_centers) or not bool((depth_scales>0).all()):
        raise ValueError('Every training camera needs a positive prior scale')
    if not torch.isfinite(means).all() or not torch.isfinite(camera_centers).all() or not torch.isfinite(depth_scales).all():
        raise ValueError('Nonfinite camera-clearance inputs')
    values=[]
    for begin in range(0,len(means),chunk_size):
        distance=torch.cdist(means[begin:begin+chunk_size],camera_centers,
            compute_mode='donot_use_mm_for_euclid_dist')
        values.append((distance/depth_scales[None]).amin(-1))
    return torch.cat(values) if values else means.new_empty(0)
