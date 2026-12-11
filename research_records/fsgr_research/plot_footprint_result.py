from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent;run=root/'20261019_footprint_v2'
names=['footprint_2','footprint_4','footprint_8','native_restart_8','resumed_8','full_native_reference','anchored_reference']
labels=['2 variables, restarted Adam','4 variables, restarted Adam','8 variables, restarted Adam','Native8, restarted Adam','Native8, loaded Adam','Full native, loaded Adam','Positions fixed, loaded Adam']
colors=['#b88642']*4+['#37866e','#555555','#333333']
rows=[]
for name in names:
 training=json.loads((run/name/'training.json').read_text());metrics=json.loads((run/name/'val.json').read_text())
 rows.append((training['trainable_parameters']/1e6,metrics['aggregate']['dreamsim']))
base=json.loads((run/'audit/val.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12.5,5.2),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
for i,((params,score),label,color) in enumerate(zip(rows,labels,colors)):
 axes[0].scatter(params,score,s=45,c=color,marker='x' if i==3 else 'o',label=f'{i+1}. {label}')
 offset=(8,6) if i!=2 else (8,-12)
 axes[0].annotate(str(i+1),(params,score),xytext=offset,textcoords='offset points',fontsize=8)
axes[0].legend(loc='upper left',bbox_to_anchor=(.01,.87),fontsize=8,frameon=False)
axes[0].axhline(base['aggregate']['dreamsim'],color='#aaaaaa',linestyle='--',linewidth=1)
axes[0].text(6,.0779,'Frozen baseline',fontsize=8,color='#777777')
axes[0].set_xscale('log');axes[0].set_xlim(5,250);axes[0].set_ylim(.0595,.0795)
axes[0].set_xlabel('Optimized variables (millions; frozen base retained)')
axes[0].set_ylabel('Validation DreamSim (lower is better)')
axes[0].set_title('Capacity reduction did not preserve strongest quality')
selected=[0,1,3,4,6]
baseline={row['image_stem']:row['dreamsim'] for row in base['per_image']}
stems=sorted(baseline);matrix=[]
for i in selected:
 values={row['image_stem']:row['dreamsim'] for row in json.loads((run/names[i]/'val.json').read_text())['per_image']}
 matrix.append([(baseline[key]-values[key])/baseline[key] for key in stems])
matrix=np.array(matrix)
im=axes[1].imshow(matrix,cmap='RdYlGn',vmin=-.4,vmax=.4,aspect='auto')
axes[1].set_xticks(range(len(stems)),[key[-3:] for key in stems]);axes[1].set_yticks(range(len(selected)),[labels[i] for i in selected],fontsize=8)
for i in range(len(selected)):
 for j in range(len(stems)):axes[1].text(j,i,f'{matrix[i,j]:+.0%}',ha='center',va='center',fontsize=9)
axes[1].set_xlabel('Validation image');axes[1].set_title('Relative improvement from baseline per view')
fig.colorbar(im,ax=axes[1],label='Fractional DreamSim reduction',shrink=.8)
fig.suptitle('Footprint pilot: one scene,600 updates, seed42; validation only')
for extension in ['png','pdf']:fig.savefig(run/('quality_capacity.'+extension),dpi=180)
