"""Rebuild diagnostic figures from saved immutable experiment JSON files."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
run=root/'20261019_bounded_matched'
audit=json.loads((run/'audit/audit.json').read_text())['views']
spec=json.loads((run/'spec.json').read_text())
names=['audit']+list(spec['variants'])
labels=['Base','Dense photo','Dense guided','Random 10%','Utility 10%','Utility 10% photo']
validation=[];seconds=[]
for name in names:
 validation.append(json.loads((run/name/'val.json').read_text())['aggregate']['dreamsim'])
 path=run/name/'training.json'
 seconds.append(json.loads(path.read_text())['seconds'] if path.exists() else 0.)
fig,axs=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
x=np.arange(len(audit));width=.38
axs[0,0].bar(x-width/2,[v['raw_image_to_cached_feature_floor'] for v in audit],width,label='Original preprocessing vs cache')
axs[0,0].bar(x+width/2,[v['training_gt_to_cached_feature_floor'] for v in audit],width,label='Actual training GT vs cache')
axs[0,0].set_yscale('log');axs[0,0].set_xticks(x,[v['stem'][-3:] for v in audit]);axs[0,0].set_ylabel('VGGT token loss at GT (log scale)');axs[0,0].set_xlabel('Training audit view');axs[0,0].legend(fontsize=8);axs[0,0].set_title('Target preprocessing mismatch')
axs[0,1].bar(x,[v['feature_norm']/v['photo_norm'] for v in audit],color='#a64b48')
axs[0,1].set_xticks(x,[v['stem'][-3:] for v in audit]);axs[0,1].set_ylabel('Weighted feature / photo gradient norm');axs[0,1].set_xlabel('Training audit view');axs[0,1].set_title('Aligned targets: gradient imbalance')
axs[1,0].barh(labels,validation,color=['#999999','#2674a7','#d18b35','#88a996','#88a996','#88a996'])
axs[1,0].invert_yaxis();axs[1,0].set_xlim(.07,.08);axs[1,0].set_xlabel('Validation DreamSim, lower is better (5 views)');axs[1,0].set_title('Guidance misses the validation gate')
axs[1,1].barh(labels,seconds,color=['#999999','#2674a7','#d18b35','#88a996','#88a996','#88a996'])
axs[1,1].invert_yaxis();axs[1,1].set_xlabel('Measured adaptation-loop seconds');axs[1,1].set_title('Teacher cost in the adaptation loop')
fig.suptitle('FSGR follow-up: one-scene exploratory diagnostics',fontsize=14)
for suffix in ['png','pdf']:fig.savefig(run/('diagnostics.'+suffix),dpi=180)
plt.close(fig)
