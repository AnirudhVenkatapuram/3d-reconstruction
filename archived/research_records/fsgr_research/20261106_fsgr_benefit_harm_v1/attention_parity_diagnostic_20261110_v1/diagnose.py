"""Read-only Adam replay; CPU reproduction is diagnostic, not a GPU parity pass."""
import copy,json,os
from pathlib import Path
import torch
torch.set_num_threads(2)
R=Path(__file__).resolve().parent
prefix=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t04_paired_growth_attribution_v1/prefixes/seed42')
meta=json.loads((prefix/'paired_prefix.json').read_text())
checkpoint=torch.load(meta['checkpoint'],map_location='cpu',weights_only=False)
keys=[k for k in checkpoint['pipeline'] if k.endswith('gauss_params.scales')]
if len(keys)!=1:raise RuntimeError('ambiguous initial scales')
initial=checkpoint['pipeline'][keys[0]]
state=checkpoint['optimizers']['scales']
ROOT=Path('/scratch/qzf7nj/wriva/fsgr_research/20261110_attention_explanation_v1/probes')
snapshots={p:torch.load(ROOT/('C00_'+p)/'first_step.pt',map_location='cpu',weights_only=True)['scales'] for p in ('aligned','permuted','uniform','error_only')}
predictions={};replay=[]
for policy,snapshot in snapshots.items():
    parameter=torch.nn.Parameter(initial.clone())
    optimizer=torch.optim.Adam([parameter],lr=.005)
    optimizer.load_state_dict(copy.deepcopy(state))
    for group in optimizer.param_groups:
        group['foreach']=False;group['fused']=False;group['capturable']=False
    parameter.grad=snapshot['gradient'].clone();optimizer.step()
    predictions[policy]=parameter.detach().clone()
    error=(parameter-snapshot['parameter']).abs()
    replay.append({'policy':policy,'max_CPU_GPU_parameter_error':float(error.max()),'mean_error':float(error.mean())})
reference=snapshots['aligned']; comparisons=[]
for policy in ('permuted','uniform','error_only'):
    other=snapshots[policy];diff=(reference['parameter']-other['parameter']).abs()
    indices=(diff>=1e-4).nonzero();entries=[]
    for index in indices.tolist():
        ix=tuple(index)
        entries.append({'index':index,'observed_parameter_difference':float(reference['parameter'][ix]-other['parameter'][ix]),
            'CPU_replay_parameter_difference':float(predictions['aligned'][ix]-predictions[policy][ix]),
            'aligned_gradient':float(reference['gradient'][ix]),'other_gradient':float(other['gradient'][ix])})
    comparisons.append({'policy':policy,'entries_exceeding_frozen_limit':entries,
        'max_abs_diff':float(diff.max()),'mean_abs_diff':float(diff.mean())})
result={'status':'DIAGNOSTIC_ONLY_FROZEN_GATE_REMAINS_FAILED',
    'initial_shape':list(initial.shape),'optimizer_groups':state['param_groups'],
    'CPU_replay':replay,'comparisons':comparisons,'slurm_job':os.environ.get('SLURM_JOB_ID'),
    'limit':'CPU Adam replay cannot establish GPU kernel causation or replace the frozen numerical gate.'}
with (R/'DIAGNOSIS.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
print(json.dumps(result,indent=2))
