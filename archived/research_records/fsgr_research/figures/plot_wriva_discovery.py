from pathlib import Path
import json,hashlib,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
methods=[('saliency_05','Magnitude, weight 0.5'),('saliency_10','Magnitude, weight 1'),('saliency_rank','Magnitude ranks'),('feature_contrast','Feature contrast'),('rgb_edges','RGB edges')]
protocols=['reconstruction','heldout']
scores={};rows=[];hashes={}
for protocol in protocols:
    run=root/f'20261027_wriva_guide_placement_{protocol}_v2'
    spec=json.loads((run/'spec.json').read_text())
    directories={arm:Path(spec.get('reference_arms',{}).get(arm,run/arm)) for arm in spec['arms']}
    data={arm:json.loads((directory/'final_validation/metrics_dreamsim.json').read_text()) for arm,directory in directories.items()}
    native=data['stock']
    scores[protocol]={}
    for arm,label in methods:
        current=data[arm]
        relative=100*(current['aggregate']['dreamsim']/native['aggregate']['dreamsim']-1)
        scores[protocol][arm]=relative
        for image in current['per_image']:
            base=next(x for x in native['per_image'] if x['image_stem']==image['image_stem'])
            rows.append(dict(protocol=protocol,method=arm,image=image['image_stem'],dreamsim_change=image['dreamsim']-base['dreamsim']))
        path=directories[arm]/'final_validation/metrics_dreamsim.json';hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()

fig,ax=plt.subplots(figsize=(8,5.8),layout='constrained')
colors=['#8ca8bd','#567b99','#126a9c','#c05c29','#3d8757']
for (arm,label),color in zip(methods,colors):
    x,y=scores['reconstruction'][arm],scores['heldout'][arm]
    ax.scatter(x,y,s=80,color=color,zorder=3)
    ax.annotate(label,(x,y),xytext=(8,8 if arm!='saliency_05' else -16),textcoords='offset points',fontsize=10)
ax.scatter([0],[0],s=85,color='black',marker='x',label='Native continuation',zorder=4)
ax.axhline(0,color='#777777',lw=.8);ax.axvline(0,color='#777777',lw=.8)
ax.set(xlabel='Dense reconstruction: DreamSim change vs native (%)',ylabel='Held-out: DreamSim change vs native (%)',title='Guide choice moves the dense / held-out trade-off')
ax.set_xlim(-1.05,.7);ax.set_ylim(-.23,.13)
ax.grid(alpha=.15);ax.legend(loc='lower left',frameon=False)
fig.suptitle('t02 WRIVA poses · 3,000 matched continuation updates · one base / order seed',fontsize=10,y=1.025)
for ext in ('png','pdf'):fig.savefig(root/f'figures/wriva_guide_tradeoff.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

views=sorted(set(r['image'] for r in rows))
limit=max(abs(r['dreamsim_change']) for r in rows)
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,protocol,title in zip(axes,protocols,['Dense reconstruction','Held-out']):
    array=np.array([[next(r['dreamsim_change'] for r in rows if r['protocol']==protocol and r['method']==arm and r['image']==view) for view in views] for arm,label in methods])
    im=ax.imshow(array,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_xticks(range(len(views)),[v.replace('image_000','') for v in views]);ax.set_yticks(range(len(methods)),[label for arm,label in methods]);ax.set_title(title);ax.set_xlabel('Validation image')
    for i in range(len(methods)):
        for j in range(len(views)):
            ax.text(j,i,f'{array[i,j]:+.4f}',ha='center',va='center',fontsize=8)
fig.colorbar(im,ax=axes,label='DreamSim change vs native (negative is better)',shrink=.8)
for ext in ('png','pdf'):fig.savefig(root/f'figures/wriva_per_view_changes.{ext}',dpi=180,bbox_inches='tight')
with (root/'figures/wriva_per_view_changes.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(root/'figures/wriva_plot_sources.json').write_text(json.dumps(dict(metrics_sha256=hashes,scope='Five paired validation views, one base and continuation-order seed. Descriptive plots, not confidence intervals or reporting-test results.',relative_changes=scores),indent=2)+'\n')
print(json.dumps(scores,indent=2))
