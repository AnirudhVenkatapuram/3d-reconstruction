from pathlib import Path
import csv,hashlib,json,statistics
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
src=Path('/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/collection_recovery_v1/results')
read=lambda n:list(csv.DictReader((src/n).open()))
summary=read('summary.csv');common=read('common_support.csv')
assert len(summary)==len(common)==216 and all(r['status']=='complete'for r in summary)
controls=json.loads((src/'controls_verified.json').read_text());assert controls['passed'] and len(controls['runs'])==216
hardware=Counter(json.loads((Path(r['output'])/'environment.json').read_text())['gpu']for r in summary);assert hardware=={'NVIDIA RTX A6000':216}
metricfiles={r['metric_path']:r['metric_sha256']for r in summary}
for p,digest in metricfiles.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest
for cap in ['t02','t04']:assert len({r['common_stems']for r in common if r['scene']==cap})==1
factors=['scene','budget','track','pose_source','renderer']
def mean_rows(rows,cap,track,pose,renderer,budget):
 a=[r for r in rows if (r['scene'],r['track'],r['pose_source'],r['renderer'],r['budget'])==(cap,track,pose,renderer,str(budget))];assert {r['seed']for r in a}=={'42','43','44'}
 return a
aggregates=[]
for kind,rows in [('conditional',summary),('six_method_common',common)]:
 for cap in ['t02','t04']:
  for track in ['reconstruction','heldout']:
   for budget in [100,90,75]:
    for pose in ['wriva','colmap','vggt']:
     for renderer in ['nerfacto','splatfacto']:
      a=mean_rows(rows,cap,track,pose,renderer,budget);row=dict(kind=kind,scene=cap,track=track,budget=budget,pose_source=pose,renderer=renderer,n_scored=int(a[0]['n_scored']))
      for metric in ['dreamsim','psnr','ssim','lpips']:
       values=[float(r[metric])for r in a];row[metric]=statistics.mean(values);row[metric+'_seed_std']=statistics.pstdev(values);row[metric+'_seed_min']=min(values);row[metric+'_seed_max']=max(values)
      aggregates.append(row)
with (out/'aggregates.csv').open('w')as f:
 w=csv.DictWriter(f,fieldnames=list(aggregates[0]));w.writeheader();w.writerows(aggregates)
lines=['# Paper1: completed A6000 descriptive results','',
 'All 216 fits are complete and the executed-controls audit passes. Values below are means across training seeds 42/43/44. Capture t02/t04 belong to one campus. No independent-site or population-level significance claim.','',
 '## Full support: six-method common target intersection','',
 '| Calibration / renderer | t02 recreation (8 views) | t02 held-out (8) | t04 recreation (3) | t04 held-out (3) |','|---|---:|---:|---:|---:|']
for pose in ['wriva','colmap','vggt']:
 for ren in ['nerfacto','splatfacto']:
  values=[]
  for cap in ['t02','t04']:
   for tr in ['reconstruction','heldout']:
    row=next(r for r in aggregates if (r['kind'],r['scene'],r['track'],r['budget'],r['pose_source'],r['renderer'])==('six_method_common',cap,tr,100,pose,ren));values.append(f"{row['dreamsim']:.4f} ± {row['dreamsim_seed_std']:.4f}")
  lines.append('| '+pose+' / '+ren+' | '+' | '.join(values)+' |')
lines+=['','The ± values are population standard deviations across only 3 training seeds, not confidence intervals. The same 8/3 common target identities are used across all budgets, tracks and seeds.','',
 '## Full support: conditional available-target results','',
 '| Calibration / renderer | t02 recreation | t02 held-out | t04 recreation | t04 held-out |','|---|---:|---:|---:|---:|']
for pose in ['wriva','colmap','vggt']:
 for ren in ['nerfacto','splatfacto']:
  values=[]
  for cap in ['t02','t04']:
   for tr in ['reconstruction','heldout']:
    row=next(r for r in aggregates if (r['kind'],r['scene'],r['track'],r['budget'],r['pose_source'],r['renderer'])==('conditional',cap,tr,100,pose,ren));values.append(f"{row['dreamsim']:.4f} (n={row['n_scored']})")
  lines.append('| '+pose+' / '+ren+' | '+' | '.join(values)+' |')
lines+=['','Do not compare the COLMAP 3-target t04conditional score with another method\'s 30-target score as if they evaluated equal coverage. At full support COLMAP registers 47/300 t04 images, with44 held-out training support images and3 reporting images, and no validation images; WRIVA/VGGT retain all300. On t02 COLMAP registers 97/100, with84 held-out support,5 validation and8 reporting images.','']
wins=[];losses=[]
for r in common:
 if r['renderer']!='nerfacto':continue
 q=next(q for q in common if q['renderer']=='splatfacto'and all(q[k]==r[k]for k in ['scene','budget','track','pose_source','seed']))
 (wins if float(q['dreamsim'])<float(r['dreamsim'])else losses).append({k:r[k]for k in ['scene','budget','track','pose_source','seed']})
assert len(wins)==100 and len(losses)==8 and all(r['scene']=='t04'and r['track']=='heldout'for r in losses)
lines+=['Splatfacto has lower common-target DreamSim in 100/108 matched comparisons, including all 54 recreation comparisons. All 8 exceptions are t04held-out cases. These are correlated method/seed/condition observations, not 108 independent scenes.','',
 '## Interpretation','',
 '- Fitting the scored views improves image agreement substantially, especially for Splatfacto. It measures reconstruction fidelity, not unseen-view generalization.',
 '- The VGGTcamera-head pipeline registers all targets but has worse t04image fidelity; registration success does not establish accurate calibration.',
 '- COLMAP has good conditional fidelity on registered targets but low t04coverage. Its surviving subset and smaller fitting set prevent an overall winner claim.',
 '- Support-budget effects are nonmonotonic. The Rtrack keeps evaluation images at every budget; shrinking context also increases their sampling share under a fixed30kbudget. Both calibration and renderer fitting change with support, so a pure image-count causal effect is not isolated.',
 '- Nativecamera refinement is off, point clouds are not used for Gaussian initialization, and renderer fits use matched per-renderer recipes onA6000. Equal30kupdates are not equal time/convergence or equal numbers of pixel observations across renderers.',
 '- Calibration sees scoring RGB in both tracks; held-out means excluded fromrendererfitting, not excluded fromallpipeline stages.',
 '- No human artifact prevalence has been measured. Blinded canonical panels are prepared; author information and ratings remainpending.','']
(out/'RESULTS_EXPLAINED.md').write_text('\n'.join(lines))
colors={'wriva':'#2677b8','colmap':'#d48012','vggt':'#9b4a9c'}
for kind,rows,title in [('six_method_common',common,'Six-method common targets'),('conditional',summary,'Available targets: COLMAP coverage differs')]:
 fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
 for i,cap in enumerate(['t02','t04']):
  for j,tr in enumerate(['reconstruction','heldout']):
   ax=axes[i,j]
   for pose in ['wriva','colmap','vggt']:
    for ren in ['nerfacto','splatfacto']:
     aa=[mean_rows(rows,cap,tr,pose,ren,b)for b in [75,90,100]];yy=[[float(r['dreamsim'])for r in a]for a in aa];means=[statistics.mean(v)for v in yy];low=[min(v)for v in yy];high=[max(v)for v in yy]
     ax.plot([75,90,100],means,color=colors[pose],linestyle='--'if ren=='nerfacto'else'-',marker='o'if ren=='nerfacto'else's',label=pose.upper()+' / '+ren)
     ax.fill_between([75,90,100],low,high,color=colors[pose],alpha=.07)
   ax.set_title(cap+' / '+tr);ax.set_ylabel('DreamSim (lower is better)');ax.set_xlabel('Non-evaluation support retained (%)');ax.set_xticks([75,90,100]);ax.grid(alpha=.2)
 handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,.97),frameon=False);fig.suptitle(title,y=1.01);fig.text(.5,.005,'Lines: means of 3 training seeds; shading: observed seed range, not confidence intervals. Same campus; fixed target identities.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.02,1,.9]);fig.savefig(out/(kind+'_budget_curves.png'),dpi=160,bbox_inches='tight');fig.savefig(out/(kind+'_budget_curves.pdf'),bbox_inches='tight');plt.close(fig)
provenance=dict(source=str(src),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in src.iterdir()if p.is_file()},builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),hardware=dict(hardware),cells=216,controls_passed=True,matched_splat_wins=len(wins),matched_splat_nonwins=losses,mean_scope='withincondition mean acrossseeds42/43/44',human_ratings_received=False)
(out/'PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n');print(out/'RESULTS_EXPLAINED.md')
