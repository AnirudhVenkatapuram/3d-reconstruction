#!/usr/bin/env python3
"""Synthetic real-gsplat GPU routing diagnostic; not an FSGR fit."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    out = Path(sys.argv[1]); result = {'status': 'ERROR', 'job_id': os.environ.get('SLURM_JOB_ID'),
        'scope': 'synthetic real gsplat rasterizer; proxy feature loss; no FSGR trainer, teacher or quality outcomes'}
    try:
        import torch
        import gsplat
        from gsplat import rasterization
        from route_adapter import capture
        from route_contract import choose_route
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        device = torch.device('cuda:0')
        gpu = torch.cuda.get_device_name(device)
        result['gpu'] = gpu
        if gpu != 'NVIDIA RTX A6000': raise RuntimeError('unexpected GPU device')
        result['torch_version'] = torch.__version__
        result['gsplat_version'] = getattr(gsplat, '__version__', 'unknown')
        result['gsplat_path'] = str(Path(gsplat.__file__).resolve())
        result['source_hashes'] = {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name('route_contract.py'), Path(__file__).with_name('route_adapter.py'))}
        result['arms'] = {}
        started = time.monotonic()
        for arm in ('C00','C10','C01','C11','CS'):
            means = torch.tensor([[-.25, .05, 2.], [.22, -.12, 2.3], [.03, .25, 1.8]], device=device, requires_grad=True)
            quat = torch.tensor([[1.,0.,0.,0.]]*3,device=device)
            scales = torch.full((3,3), .12,device=device)
            opacity = torch.tensor([.7,.6,.8],device=device)
            colors = torch.tensor([[.8,.1,.2],[.1,.7,.3],[.2,.1,.9]],device=device)
            view = torch.eye(4,device=device).unsqueeze(0)
            k = torch.tensor([[[45.,0.,16.],[0.,45.,16.],[0.,0.,1.]]],device=device)
            img, _, info = rasterization(means,quat,scales,opacity,colors,view,k,32,32,packed=False,absgrad=True)
            xy = info['means2d']; xy.retain_grad()
            yy = torch.linspace(0,1,32,device=device).view(1,32,1,1)
            xx = torch.linspace(0,1,32,device=device).view(1,1,32,1)
            photo = (img * (1.0 + xx)).sum()
            feature = (img.square() * (0.2 + yy)).sum()
            ps, pa = capture(photo,xy,1.0)
            cs, ca = capture(photo+feature,xy,1.0)
            radii = info['radii']
            if radii.shape != ps.shape[:-1]: raise RuntimeError(f'radii shape {tuple(radii.shape)} != {tuple(ps.shape[:-1])}')
            chosen = choose_route(arm,ps,cs,pa,ca,visible_mask=radii>0)
            (photo + (feature if chosen.apply_feature_to_parameters else feature*0)).backward()
            ordinary = getattr(xy,'absgrad',None)
            expected = ca if chosen.apply_feature_to_parameters else pa
            if ordinary is None or not torch.allclose(ordinary,expected,atol=1e-6,rtol=1e-5):
                raise RuntimeError('ordinary and captured rasterizer absgrad mismatch')
            if means.grad is None or not torch.isfinite(means.grad).all(): raise RuntimeError('invalid means gradient')
            torch.cuda.synchronize()
            result['arms'][arm] = {'parameter_grad':means.grad.detach().cpu().tolist(),
                'photo_signed':ps.detach().cpu().tolist(),'combined_signed':cs.detach().cpu().tolist(),
                'photo_abs':pa.detach().cpu().tolist(),'combined_abs':ca.detach().cpu().tolist(),
                'selected_abs':chosen.adc_absgrad.cpu().tolist(),'ratio':chosen.magnitude_ratio,
                'visible_count':int((radii>0).sum().item())}
        arms=result['arms']; tensor=lambda arm:torch.tensor(arms[arm]['parameter_grad'])
        for arm in ('C11','CS'):
            if not torch.allclose(tensor('C10'),tensor(arm),atol=1e-6,rtol=1e-5):raise RuntimeError('feature parameter gradients differ')
        if not torch.allclose(tensor('C00'),tensor('C01'),atol=1e-6,rtol=1e-5):raise RuntimeError('photo parameter gradients differ')
        if torch.allclose(tensor('C00'),tensor('C10'),atol=1e-6,rtol=1e-5):raise RuntimeError('proxy feature gradient was ineffective')
        a=arms['C11']
        if torch.allclose(torch.tensor(a['photo_abs']),torch.tensor(a['combined_abs']),atol=1e-6,rtol=1e-5):raise RuntimeError('proxy did not change ADC statistic')
        result.update(status='PASS_SYNTHETIC_REAL_RASTER_ONLY', elapsed_seconds=time.monotonic()-started,
                      max_memory_bytes=torch.cuda.max_memory_allocated())
    except BaseException as exc:
        result.update(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
    with out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    if result['status'] != 'PASS_SYNTHETIC_REAL_RASTER_ONLY': raise SystemExit(1)


if __name__=='__main__': main()
