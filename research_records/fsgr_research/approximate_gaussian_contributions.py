"""Coarse-grid alpha-compositing contribution diagnostic, independent of GT RGB."""
import torch


def score_contributions(info, opacity, accumulation, grid_width=32, grid_height=24):
    height,width=accumulation.shape[:2];device=opacity.device
    xs=torch.linspace(0,width-1,grid_width,device=device).round().long()
    ys=torch.linspace(0,height-1,grid_height,device=device).round().long()
    yy,xx=torch.meshgrid(ys,xs,indexing='ij');pixels=torch.stack((xx.flatten()+.5,yy.flatten()+.5),-1)
    centers=info['means2d'][0];conics=info['conics'][0];depths=info['depths'][0];radii=info['radii'][0]
    if radii.ndim==2:radii=radii.amax(-1)
    indices=torch.where(radii>0)[0];indices=indices[depths[indices].argsort(stable=True)]
    score=torch.zeros_like(opacity);transmittance=torch.ones(len(pixels),device=device)
    for begin in range(0,len(indices),2000):
        ids=indices[begin:begin+2000];delta=pixels[None]-centers[ids,None]
        conic=conics[ids];power=.5*(conic[:,0,None]*delta[...,0].square()+conic[:,2,None]*delta[...,1].square())+conic[:,1,None]*delta[...,0]*delta[...,1]
        alpha=(opacity[ids,None]*(-power).exp()).clamp(max=.999)
        # Approximate native tile bounds as well as its per-sample alpha cutoff.
        lower=((centers[ids]-radii[ids,None])/16).floor()
        upper=((centers[ids]+radii[ids,None])/16).ceil()
        tiles=(pixels/16).floor();inside=((tiles[None]>=lower[:,None])&(tiles[None]<upper[:,None])).all(-1)
        alpha=torch.where((power>=0)&inside&(alpha>=1/255),alpha,torch.zeros_like(alpha))
        remaining=(1-alpha).cumprod(0);exclusive=torch.cat((torch.ones_like(remaining[:1]),remaining[:-1]),0)
        weights=alpha*exclusive*transmittance[None];score[ids]=weights.mean(-1)
        transmittance*=remaining[-1]
        if bool((transmittance<1e-5).all()):break
    predicted=1-transmittance;actual=accumulation[yy,xx,0].flatten()
    error=(predicted-actual).abs()
    audit=dict(grid_width=grid_width,grid_height=grid_height,alpha_mean_absolute_error=float(error.mean()),
        alpha_max_absolute_error=float(error.max()),predicted_mean_alpha=float(predicted.mean()),actual_mean_alpha=float(actual.mean()),
        contribution_sum=float(score.sum()),visible_projected_gaussians=len(indices),last_processed_offset=begin)
    if audit['alpha_mean_absolute_error']>.005:
        raise RuntimeError('Coarse contribution model does not reproduce native alpha closely enough: '+str(audit))
    return score,audit
