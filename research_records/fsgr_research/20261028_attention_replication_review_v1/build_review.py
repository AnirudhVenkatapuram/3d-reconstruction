from pathlib import Path
import datetime,hashlib,html,json,shutil,statistics
from PIL import Image,ImageDraw,ImageFont
ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf');OUT=Path(__file__).resolve().parent
BASE=Path('/scratch/qzf7nj/wriva/fsgr_research');regions=json.loads((OUT/'EXPLORATORY_REGIONS.json').read_text());boxes={r['stem']:tuple(r['box_xyxy_pixels']) for r in regions['regions']}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
font=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',17)
small=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',14)
rows=[];plans={};sources=[]
for track,tag in [('recreation','20261028_t02_global_attention_ablation_v1'),('heldout','20261028_t02_heldout_attention_ablation_v1'),('heldout','20261028_t02_attention_followup_v1')]:
 stage=BASE/tag;plan=json.loads((stage/'PLAN.json').read_text());plans.setdefault(track,dict(arms={}));plans[track]['arms'].update(plan['arms']);sources.append(dict(path=str(stage/'PLAN.json'),sha256=sha(stage/'PLAN.json')))
 assert plan['evaluation_images_intentionally_in_training']==(track=='recreation')
 for t in plan['tasks']:
  path=Path(t['case'])/t['arm'];audit=path/'component_audit.json';m=path/'validation/metrics_dreamsim.json';complete_score=m.exists()
  if not complete_score:m=path/'validation/metrics.json'
  row=dict(track=track,seed=t['seed'],arm=t['arm'],status='pending')
  if audit.exists() and m.exists():
   a=json.loads(audit.read_text());v=json.loads(m.read_text());assert a['iterations']==30000 and a['status']=='passed' and v['num_images']==5
   assert not v['reporting_test_scored']
   sources.extend(dict(path=str(p),sha256=sha(p)) for p in [audit,m])
   row.update(status='complete' if complete_score else 'render_complete_dreamsim_pending',aggregate=v['aggregate'],per_image=v['per_image'],gaussians=a['final_gaussians'],seconds=a['seconds'])
   for item in v['per_image']:
    stem=item['image_stem'];assert stem in boxes
    pair=path/'validation/pairs';src=pair/f'pred_{stem}.png';gt=pair/f'gt_{stem}.png'
    assert sha(src)==item['prediction_sha256'] and sha(gt)==item['ground_truth_sha256']
    ref=next(r for r in regions['regions'] if r['stem']==stem)
    original=ROOT/'local_artifacts/fsgr_research/20261028_heldout_reference_roi_review_v1/references'/(stem+'.png')
    assert sha(original)==ref['reference_sha256']
    assert Image.open(gt).convert('RGB').tobytes()==Image.open(original).convert('RGB').tobytes()
    for name,p in [(f'{track}/s{t["seed"]}/{t["arm"]}/{stem}',src),(f'reference/{stem}',gt)]:
     dest=OUT/'images'/(name+'.png');dest.parent.mkdir(parents=True,exist_ok=True)
     if not dest.exists():shutil.copy2(p,dest)
     assert sha(dest)==sha(p)
     crop=OUT/'crops'/(name+'.png');crop.parent.mkdir(parents=True,exist_ok=True)
     if not crop.exists():Image.open(p).crop(boxes[stem]).save(crop)
  rows.append(row)
# Display panels: same source rectangles and resizing for every column. Exact PNGs remain linked.
(OUT/'panels').mkdir(exist_ok=True)
for track in plans:
 for seed in [42,43,44]:
  available=[r for r in rows if r['track']==track and r['seed']==seed and r['status']!='pending']
  if not available:continue
  arms=['native','attention_adc','attention_error_adc']
  for stem in boxes:
   entries=[('Reference',OUT/'images/reference'/(stem+'.png'),None)]+[(arm,OUT/'images'/track/f's{seed}'/arm/(stem+'.png'),next((r for r in available if r['arm']==arm),None)) for arm in arms]
   canvas=Image.new('RGB',(4*420,650),'#f6f7f9');draw=ImageDraw.Draw(canvas)
   draw.text((12,8),f'{track} / seed{seed} / {stem} — whole image and same reference-selected crop',font=font,fill='black')
   for i,(label,p,r) in enumerate(entries):
    x=i*420+8;draw.text((x,40),label,font=font,fill='black')
    if p.exists():
     im=Image.open(p).convert('RGB');im.thumbnail((404,303),Image.Resampling.LANCZOS);canvas.paste(im,(x,70))
     crop=Image.open(p).convert('RGB').crop(boxes[stem]);crop.thumbnail((404,230),Image.Resampling.LANCZOS);canvas.paste(crop,(x,402))
     text='reference-selected structural crop'
     if r:
      v=next(v for v in r['per_image'] if v['image_stem']==stem);text=f'DreamSim {v["dreamsim"]:.5f}' if 'dreamsim' in v else 'DreamSim pending'
     draw.text((x,378),text,font=small,fill='black')
    else:draw.text((x,100),'Pending endpoint',font=font,fill='black')
   canvas.save(OUT/'panels'/f'{track}_s{seed}_{stem}.png')
summary=[]
for track,p in plans.items():
 for arm in p['arms']:
  rr=[r for r in rows if r['track']==track and r['arm']==arm and r['status']=='complete']
  summary.append(dict(track=track,arm=arm,completed=len(rr),dreamsim_mean=statistics.mean(r['aggregate']['dreamsim'] for r in rr) if rr else None))
result=dict(built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,summary=summary,sources=sources,exploratory_regions=regions,reporting_test_scored=False,human_verified=False,scope='Qualitative AI review and existing whole-image scores; no confirmatory crop metrics or task-importance annotations.')
(OUT/'SNAPSHOT.json').write_text(json.dumps(result,indent=2)+'\n')
table=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [s['track'],s['arm'],str(s['completed'])+'/3',f'{s["dreamsim_mean"]:.6f}' if s['dreamsim_mean'] is not None else 'pending'])+'</tr>' for s in summary)
page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FSGR: structural-detail visual assessment</title><style>body{font:16px/1.5 system-ui;max-width:1500px;padding:22px;margin:auto;background:#f3f6f9;color:#162639}select,button{font:inherit;padding:6px;margin:5px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}figure{margin:0;padding:10px;background:white;border-radius:10px}img{width:100%;height:auto}figcaption{font-size:14px}.notice{background:#fff0c9;padding:14px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;padding:7px;border-bottom:1px solid #ddd}a{color:#07598d}</style>
<h1>Are the important structures clearer?</h1><p id="status"></p><p class="notice">Recreation uses all100 photographs in training. Held-out uses85 training photographs and excludes all15 scoring targets from student and teacher RGB. Only five validation-designated targets are scored here. Compare these tasks separately.</p><p>The crops show windows, doors, facade lettering and related structures. An AI selected these rectangles from the references after reading whole-image scores, before opening these held-out predictions. They are exploratory visual aids. They are not human-verified importance masks or a confirmatory region-metric study. Every view uses the same rectangle for every method and seed. Click an image for the exact pixels.</p>
<label>Track <select id="track"><option>heldout</option><option>recreation</option></select></label><label>Seed <select id="seed"><option>42</option><option>43</option><option>44</option></select></label><label>View <select id="view">VIEWS</select></label><label>Display <select id="mode"><option value="crops">Structural crop</option><option value="images">Whole image</option></select></label><div class="grid" id="grid"></div><h2>Whole-image DreamSim (lower is better)</h2><p>Means use available completed seeds; a partial method row cannot establish a three-seed result. Crops are not scored in this package.</p><div class="scroll"><table><tr><th>Track</th><th>Method</th><th>Seeds</th><th>DreamSim</th></tr>TABLE</table></div><p><a href="SNAPSHOT.json">All per-view scores and provenance</a> · <a href="EXPLORATORY_REGIONS.json">Crop definitions and selection status</a> · <a href="FINDINGS.md">Visual review</a></p><script>
const D=DATA;const T=document.querySelector('#track'),S=document.querySelector('#seed'),V=document.querySelector('#view'),M=document.querySelector('#mode'),G=document.querySelector('#grid');document.querySelector('#status').textContent='Dated snapshot: '+D.built_utc+'. Does not update automatically.';
function show(){G.replaceChildren();const root=M.value,stem=V.value;function card(label,key,desc){let f=document.createElement('figure');if(key){let a=document.createElement('a'),im=document.createElement('img');a.href=root+'/'+key+'.png';im.src=a.href;im.alt=label+' '+stem;a.append(im);f.append(a);}let c=document.createElement('figcaption');c.textContent=label+' — '+desc;f.append(c);G.append(f);}card('Reference','reference/'+stem,'same rectangle for every method');for(const r of D.rows.filter(r=>r.track===T.value&&r.seed===Number(S.value))){const v=r.per_image?.find(v=>v.image_stem===stem);card(r.arm,r.status==='pending'?null:`${r.track}/s${r.seed}/${r.arm}/${stem}`,v?('dreamsim' in v?'whole-image DreamSim '+v.dreamsim.toFixed(5):'render complete; DreamSim pending'):'pending endpoint');}}
[T,S,V,M].forEach(e=>e.addEventListener('change',show));show();</script>'''
page=page.replace('VIEWS',''.join('<option>'+s+'</option>' for s in boxes)).replace('TABLE',table).replace('DATA',json.dumps(result).replace('<','\\u003c'))
(OUT/'index.html').write_text(page)
print(json.dumps(dict(output=str(OUT),complete=sum(r['status']=='complete' for r in rows),rendered_score_pending=sum(r['status']=='render_complete_dreamsim_pending' for r in rows),panels=len(list((OUT/'panels').glob('*.png'))))))
