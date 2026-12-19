"""Same-input Adam replay only; not an actual trainer hook isolation pass."""
import copy,json,os
from pathlib import Path
import torch
torch.set_num_threads(2)
R=Path(__file__).resolve().parent
prefix=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t04_paired_growth_attribution_v1/prefixes/seed42')
meta=json.loads((prefix/'paired_prefix.json').read_text())
ck=torch.load(meta['checkpoint'],map_location='cpu',weights_only=False)
root=Path('/scratch/qzf7nj/wriva/fsgr_research/20261110_attention_explanation_v1/probes')
results=[]
for arm in ('C00','C11'):
 snap=torch.load(root/(arm+'_aligned')/'first_step.pt',map_location='cpu',weights_only=True)
 for name,item in snap.items():
  matches=[k for k in ck['pipeline'] if k.endswith('gauss_params.'+name)]
  if len(matches)!=1:raise RuntimeError(name)
  initial=ck['pipeline'][matches[0]].cuda(); reference=None
  for policy in ('aligned','permuted','uniform','error_only'):
   p=torch.nn.Parameter(initial.clone()); opt=torch.optim.Adam([p]);opt.load_state_dict(copy.deepcopy(ck['optimizers'][name]))
   for group in opt.param_groups:group.update(foreach=False,fused=False,capturable=False)
   for state in opt.state.values():
    for key,value in state.items():
     if isinstance(value,torch.Tensor) and key!='step':state[key]=value.cuda()
   p.grad=item['gradient'].cuda().clone(); opt.step();value=p.detach()
   if reference is None:reference=value.clone()
   results.append(dict(arm=arm,parameter=name,policy=policy,max_abs_diff=float((value-reference).abs().max()),mean_abs_diff=float((value-reference).abs().mean())))
assert all(x['max_abs_diff']==0 for x in results)
assert 'RTX A6000' in torch.cuda.get_device_name()
result=dict(status='PASS_IDENTICAL_INPUT_GPU_ADAM_REPLAY_ONLY',checks=results,job=os.environ.get('SLURM_JOB_ID'),limits='Identical gradients isolate optimizer replay only. Actual GPU policy-hook isolation remains required; original independent-run gate remains failed.')
with (R/'SAME_INPUT_GPU_ADAM.json').open('x') as f:json.dump(result,f,indent=2)
print(result['status'])
