#!/usr/bin/env python3
"""CPU inventory of candidate metric weights; does not instantiate metrics."""
import hashlib
import json
import os
from pathlib import Path
import sys

files = {
    'alexnet_backbone': '/home/qzf7nj/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth',
    'torchmetrics_lpips_alex': '/home/qzf7nj/.conda/envs/ns2/lib/python3.11/site-packages/torchmetrics/functional/image/lpips_models/alex.pth',
    'dreamsim_openclip_candidate': '/scratch/qzf7nj/models/dreamsim/open_clip_vitb32_pretrain.pth.tar',
}
rows = {}
for key, raw in files.items():
    path = Path(raw)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    rows[key] = {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}
out = {'job_id': os.environ.get('SLURM_JOB_ID'), 'status': 'OBSERVED_NOT_A_RELEASE',
       'files': rows, 'limitations': 'Candidate file identity only; actual model resolution, dependency loading, model state and preprocessing not verified.'}
with Path(sys.argv[1]).open('x') as f:
    json.dump(out, f, indent=2); f.write('\n')
