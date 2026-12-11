"""Describe interpretable footprint changes without selecting on test scores."""
from pathlib import Path
import json,sys,datetime
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());torch.set_num_threads(4)
checkpoint=torch.load(spec['checkpoint'],map_location='cpu',mmap=True,weights_only=False)
def base(name):
 matches=[value for key,value in checkpoint['pipeline'].items() if key.endswith('gauss_params.'+name)]
 if len(matches)!=1:raise ValueError('Ambiguous checkpoint attribute')
 return matches[0]
logits=base('opacities');quats=base('quats');reports={}
fig,axes=plt.subplots(3,3,figsize=(11,8),layout='constrained')
def describe(value):
 value=value.float().flatten()
 quantiles=torch.quantile(value,torch.tensor([0.,.01,.1,.5,.9,.99,1.])).tolist()
 return {'mean':float(value.mean()),'rms':float(value.square().mean().sqrt()),'quantiles_0_1_10_50_90_99_100pct':quantiles}
for i,dimension in enumerate([2,4,8]):
 name='footprint_'+str(dimension);path=run/name/'footprint.pt'
 if not path.exists():
  reports[name]={'complete':False}
  for ax in axes[i]:ax.set_axis_off()
  continue
 state=torch.load(path,map_location='cpu',weights_only=False)['state']
 scale=state['log_scale_offset'];opacity=state['opacity_offset']
 alpha_delta=(logits+opacity).sigmoid()-logits.sigmoid()
 isotropic=scale.mean(-1);anisotropy=(scale-isotropic[:,None]).square().mean(-1).sqrt()
 edited=(scale.abs().sum(-1)+opacity.abs().sum(-1))>0
 report={'complete':True,'gaussians':len(scale),'changed_scale_or_opacity_fraction':float(edited.float().mean()),
  'mean_log_scale_change':describe(isotropic),'axis_anisotropy_change_rms':describe(anisotropy),
  'opacity_logit_change':describe(opacity),'actual_opacity_change':describe(alpha_delta)}
 if dimension>2:
  centered=scale-scale.mean(0)
  covariance=centered.T@centered/max(1,len(scale)-1)
  eigenvalues=torch.linalg.eigvalsh(covariance).flip(0).clamp_min(0)
  report['scale_covariance_eigenvalues']=eigenvalues.tolist()
  report['scale_covariance_first_direction_energy_fraction']=float(eigenvalues[0]/eigenvalues.sum().clamp_min(1e-20))
 axes[i,0].hist(isotropic.numpy(),bins=100,range=(-.5,.5),color='#477b9f')
 axes[i,1].hist(alpha_delta.flatten().numpy(),bins=100,range=(-.3,.3),color='#37866e')
 if dimension==8:
  original=torch.nn.functional.normalize(quats,dim=-1)
  updated=torch.nn.functional.normalize(quats+state['quaternion_offset'],dim=-1)
  dot=(original*updated).sum(-1).abs().clamp(0,1)
  angle=2*torch.acos(dot)*180/np.pi
  report['quaternion_rotation_change_degrees']=describe(angle)
  axes[i,2].hist(angle.numpy(),bins=100,range=(0,30),color='#b88642')
 else:
  axes[i,2].text(.5,.5,'Orientation fixed',ha='center',va='center',transform=axes[i,2].transAxes)
 axes[i,0].set_ylabel(f'{dimension} variables / Gaussian\nPrimitive count')
 reports[name]=report
for ax,title in zip(axes[0],['Mean log-size change','Actual opacity change','Rotation change (degrees)']):ax.set_title(title)
fig.suptitle('Footprint parameter diagnostics; fixed plot ranges omit tails, full quantiles saved')
for extension in ['png','pdf']:fig.savefig(run/('parameter_diagnostics.'+extension),dpi=160)
payload={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'variants':reports,
 'note':'Distribution/covariance diagnostics only. These do not establish perceptual compression, semantic importance or a novel architecture.'}
(run/'parameter_diagnostics.json').write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload,indent=2))
