from pathlib import Path
from collections import defaultdict
import datetime,hashlib,html,json,os,shutil,statistics
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent;BASE=OUT.parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
regions=read(OUT/'EXPLORATORY_REGIONS.json');boxes={r['stem']:tuple(r['box_xyxy_pixels']) for r in regions['regions']}
rows=[];crops=[];sources=[]
for cohort,tag,crop_tag in [
    ('dropout','20261029_t02_dropout_attention_v1','20261029_t02_structural_crops_dropout_v1'),
    ('dropout','20261029_t02_dropout_attribution_v1','20261029_t02_structural_crops_attribution_v1'),
    ('consistency','20261029_t02_render_consistency_v1','20261029_t02_structural_crops_consistency_v1')]:
    stage=BASE/tag;p=read(stage/'PLAN.json');receipt=read(stage/'execution.json')
    assert sha(stage/'PLAN.json')==receipt['plan_sha256']
    for name,digest in p['source_sha256'].items():assert sha(stage/'source'/name)==digest
    for seed,case in p['cases'].items():assert sha(Path(case)/'spec.json')==p['case_spec_sha256'][seed]
    results=stage/'FOLLOWUP_RESULTS.json';result=read(results)
    assert result['all_expected_endpoints_complete'] and not result['reporting_test_scored']
    sources.extend(dict(path=str(path),sha256=sha(path)) for path in [stage/'PLAN.json',results])
    cr=BASE/crop_tag/'ROI_RESULTS.json';crop=read(cr)
    assert crop['completed']==crop['expected'] and not crop['human_verified'] and not crop['reporting_test_scored']
    sources.append(dict(path=str(cr),sha256=sha(cr)));crops+=crop['rows']
    for r in result['rows']:
        assert r['status']=='complete' and not r['failures'];r=dict(r,cohort=cohort)
        task=r['task'];directory=Path(task['case'])/task['arm'];metric=directory/'validation/metrics_dreamsim.json'
        m=read(metric);assert m['num_images']==5 and not m['reporting_test_scored']
        c=next(c for c in crop['rows'] if c['task']['seed']==task['seed'] and c['task']['arm']==task['arm'])
        assert c['source_metric_sha256']==sha(metric)
        if cohort=='dropout':
            a=read(directory/'DROPOUT_AUDIT.json')
            assert a['active_training_renders']==(28999 if p['arms'][task['arm']]['dropout'] else 0)
        else:
            a=read(directory/'CONSISTENCY_AUDIT.json')
            assert a['auxiliary_renders']==(28999 if p['arms'][task['arm']]['rdr_weight'] else 0)
            assert a['primary_adc_info_restored'] and a['sampler_rng_preserved']
        for v in m['per_image']:
            stem=v['image_stem'];assert stem in boxes
            for kind in ['gt','pred']:
                original=directory/'validation/pairs'/f'{kind}_{stem}.png'
                assert sha(original)==v['ground_truth_sha256' if kind=='gt' else 'prediction_sha256']
                key=f'reference/{stem}' if kind=='gt' else f'{cohort}/s{task["seed"]}/{task["arm"]}/{stem}'
                dest=OUT/'images'/(key+'.png');dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    try:os.link(original,dest)
                    except OSError:shutil.copy2(original,dest)
                assert sha(dest)==sha(original)
                dest=OUT/'crops'/(key+'.png');dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():Image.open(original).crop(boxes[stem]).save(dest)
        r['crop_aggregate']=c['aggregate'];rows.append(r)
assert len(rows)==len(crops)==36
groups=defaultdict(list)
for r in rows:groups[(r['cohort'],r['task']['arm'])].append(r)
summaries=[]
for (cohort,arm),rr in groups.items():
    assert len(rr)==3
    summaries.append(dict(cohort=cohort,arm=arm,
        whole={k:statistics.mean(r['aggregate'][k] for r in rr) for k in ['dreamsim','psnr','ssim','lpips']},
        crop={k:statistics.mean(r['crop_aggregate'][k] for r in rr) for k in ['dreamsim','psnr','ssim','lpips','gradient_mae']},
        gaussian_mean=statistics.mean(r['final_gaussians'] for r in rr),seconds_mean=statistics.mean(r['seconds'] for r in rr),
        seed_dreamsim={r['task']['seed']:r['aggregate']['dreamsim'] for r in rr}))
contrasts=[]
for cohort,candidate,controls in [('dropout','attention_error_drop',['drop_zero','drop_zero_repeat','attention_error_zero','drop_only','error_drop','shifted_attention_error_drop']),
                                 ('consistency','rdr_attention',['rdr_zero','rdr_zero_repeat','rdr_only','rdr_attention_zero']),
                                 ('consistency','rdr_only',['rdr_zero','rdr_zero_repeat'])]:
    for control in controls:
        deltas=[]
        for seed in [42,43,44]:
            get=lambda a:next(r for r in rows if r['cohort']==cohort and r['task']['seed']==seed and r['task']['arm']==a)
            a,b=get(candidate),get(control);bv={v['image_stem']:v for v in b['per_image']}
            per=[]
            for v in a['per_image']:
                assert v['ground_truth_sha256']==bv[v['image_stem']]['ground_truth_sha256']
                per.append(dict(stem=v['image_stem'],dreamsim_delta=v['dreamsim']-bv[v['image_stem']]['dreamsim']))
            deltas.append(dict(seed=seed,whole=a['aggregate']['dreamsim']-b['aggregate']['dreamsim'],crop=a['crop_aggregate']['dreamsim']-b['crop_aggregate']['dreamsim'],per_view=per))
        contrasts.append(dict(cohort=cohort,candidate=candidate,control=control,per_seed=deltas,
            whole_mean_delta=statistics.mean(d['whole'] for d in deltas),crop_mean_delta=statistics.mean(d['crop'] for d in deltas),seeds_improved=sum(d['whole']<0 for d in deltas)))
data=dict(built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,crop_rows=crops,summary=summaries,contrasts=contrasts,sources=sources,
          completed=36,expected=36,human_verified=False,reporting_test_scored=False,significance_claim=False,
          scope='Completed three-seed t02 validation experiments; no reliable FSGR advantage established; fixed crops exploratory')
(OUT/'RESULTS.json').write_text(json.dumps(data,indent=2)+'\n')
fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=False)
for row,cohort in enumerate(['dropout','consistency']):
    ss=[s for s in summaries if s['cohort']==cohort]
    for col,kind in enumerate(['whole','crop']):
        ax=axes[row,col]
        for y,s in enumerate(ss):
            vals=[r['aggregate' if kind=='whole' else 'crop_aggregate']['dreamsim'] for r in groups[(cohort,s['arm'])]]
            for x,color in zip(vals,['#3276ba','#dc7e23','#2a9567']):ax.scatter(x,y,color=color,s=28)
            ax.scatter(s[kind]['dreamsim'],y,color='black',marker='x',s=45)
        ax.set_yticks(range(len(ss)),[s['arm'] for s in ss]);ax.invert_yaxis();ax.set_xlabel('DreamSim (lower is better)')
        ax.set_title(cohort+': '+('whole image' if kind=='whole' else 'fixed structural crop'));ax.grid(axis='x',alpha=.2)
fig.suptitle('Every seed retained; black crosses are means, not confidence intervals')
fig.tight_layout();fig.savefig(OUT/'all_seed_scores.png',dpi=170);fig.savefig(OUT/'all_seed_scores.pdf');plt.close(fig)
font=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',15)
(OUT/'panels').mkdir(exist_ok=True)
for cohort in ['dropout','consistency']:
    arms=['drop_zero','attention_error_zero','attention_error_drop','shifted_attention_error_drop'] if cohort=='dropout' else ['rdr_zero','rdr_zero_repeat','rdr_only','rdr_attention']
    for seed in [42,43,44]:
        for stem in boxes:
            keys=[('Reference',f'reference/{stem}')]+[(a,f'{cohort}/s{seed}/{a}/{stem}') for a in arms]
            canvas=Image.new('RGB',(1800,560),'#f4f6fa');draw=ImageDraw.Draw(canvas)
            draw.text((8,5),f'{cohort}, seed{seed}, {stem}; whole image plus identical reference-defined crop',font=font,fill='black')
            for i,(label,key) in enumerate(keys):
                x=i*360+5;draw.text((x,32),label,font=font,fill='black')
                for folder,y,shape in [('images',60,(350,265)),('crops',340,(350,210))]:
                    tile=Image.open(OUT/folder/(key+'.png')).convert('RGB');tile.thumbnail(shape);canvas.paste(tile,(x,y))
            canvas.save(OUT/'panels'/f'{cohort}_s{seed}_{stem}.png')
def table(cohort):
    text='<table><tr><th>Method</th><th>Whole DreamSim ↓</th><th>Crop DreamSim ↓</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th></tr>'
    for s in summaries:
        if s['cohort']==cohort:text+=f'<tr><td>{s["arm"]}</td><td>{s["whole"]["dreamsim"]:.5f}</td><td>{s["crop"]["dreamsim"]:.5f}</td><td>{s["whole"]["psnr"]:.3f}</td><td>{s["whole"]["ssim"]:.4f}</td><td>{s["whole"]["lpips"]:.4f}</td></tr>'
    return text+'</table>'
page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FSGR: completed dropout and consistency results</title><style>body{font:16px/1.5 system-ui;max-width:1550px;margin:auto;padding:20px;color:#183047;background:#f4f6fa}p{max-width:1050px}.notice{background:#fff0c9;padding:14px}select{font:inherit;padding:6px;margin:5px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}figure{margin:0;padding:10px;background:white}img{width:100%;height:auto}figcaption{font-size:14px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}</style>
<h1>The complete dropout and consistency tests</h1><p>All36 final30k fits completed successfully:15 dropout interaction,6 error/shift controls and15 full/dropout consistency fits. All180 fixed structural-crop pairs are scored. Each method uses seeds42/43/44; all views and failures remain visible.</p>
<p class="notice">The encouraging first-seed dropout result did not establish a reliable FSGR gain. Adding dropout worsens mean DreamSim compared with guidance alone. Shifted attention beats aligned attention in every seed. The consistency fallback also fails to show a reliable combined-method benefit.</p>
<p>Zero and zero-repeat are identical guidance-disabled recipes in separate processes. Attention-error steers growth using VGGT attention and reconstruction mismatch. Shifted attention preserves the map values while moving their locations. In the first cohort, dropout temporarily hides blobs in the main training render. In the consistency cohort, ordinary full-render GT training is preserved and an additional loss compares full and dropout renders. Evaluation renders every blob.</p>
<p>All runs use85 t02 training photographs, fixed WRIVA poses and A6000 GPUs. The15 validation/reporting targets are excluded from both student and teacher RGB. These results use the same five validation targets; the10 reporting views remain unscored. Feature loss and saliency-weighted L1 are off. This does not test every possible FSGR architecture.</p>
<h2>Dropout interaction and attribution: three-seed means</h2><div class="scroll">TABLE1</div>
<h2>Full/dropout consistency: three-seed means</h2><div class="scroll">TABLE2</div>
<p>The combination does not preserve the selected structural crops better than its controls. These fixed AI-defined regions are exploratory, not independently verified human importance masks. Crop and whole-image scores assess different inputs. Numerical repeat variation is substantial; neither small differences nor near equality establish statistical equivalence.</p>
<a href="all_seed_scores.pdf"><img src="all_seed_scores.png" alt="All seed scores and means for both completed cohorts"></a>
<h2>Inspect every prediction</h2><label>Cohort<select id="cohort"><option>dropout</option><option>consistency</option></select></label><label>Seed<select id="seed"><option>42</option><option>43</option><option>44</option></select></label><label>View<select id="view">VIEWS</select></label><label>Display<select id="mode"><option value="images">Whole image</option><option value="crops">Structural crop</option></select></label><div class="grid" id="grid"></div>
<p>The t04 dropout confirmation was prepared but not launched because the declared validation screen failed. Both tested next-step families are now complete; no additional training is queued by this batch. Lower image distance is not measured 3D surface accuracy or text readability.</p><p><a href="FINDINGS.md">Interpretation</a> · <a href="RESULTS.json">Every metric, seed/view contrast and source hash</a></p>
<script>const D=DATA;const C=document.querySelector('#cohort'),S=document.querySelector('#seed'),V=document.querySelector('#view'),M=document.querySelector('#mode'),G=document.querySelector('#grid');function show(){G.replaceChildren();let stem=V.value;function card(label,key,note){let f=document.createElement('figure'),a=document.createElement('a'),im=document.createElement('img'),c=document.createElement('figcaption');a.href=M.value+'/'+key+'.png';im.src=a.href;im.alt=label+' '+stem;a.append(im);c.textContent=label+' — '+note;f.append(a,c);G.append(f)}card('Reference',`reference/${stem}`,'same target pixels for every method');for(let r of D.rows.filter(r=>r.cohort===C.value&&r.task.seed===Number(S.value))){let v=r.per_image.find(v=>v.image_stem===stem),crop=D.crop_rows.find(c=>c.task.arm===r.task.arm&&c.task.seed===r.task.seed).per_region.find(c=>c.stem===stem);card(r.task.arm,`${r.cohort}/s${r.task.seed}/${r.task.arm}/${stem}`,'whole DreamSim '+v.dreamsim.toFixed(5)+'; crop '+crop.dreamsim.toFixed(5))}}[C,S,V,M].forEach(e=>e.addEventListener('change',show));show();</script>'''
page=page.replace('TABLE1',table('dropout')).replace('TABLE2',table('consistency')).replace('VIEWS',''.join('<option>'+s+'</option>' for s in boxes)).replace('const D=DATA;','const D='+json.dumps(data).replace('</','<\\/')+';')
(OUT/'index.html').write_text(page)
lines=['# Completed dropout and consistency results','',data['built_utc'],'',
    'All36 full fits and180 fixed-crop pairs completed. No reporting-target scoring. No reliable positive FSGR claim from this batch.','',
    '## Dropout interaction',
    'Combined mean whole DreamSim0.296338 vs zero0.310686/repeat0.313488 and attention×error alone0.283284. It improves against each zero control in2/3 seeds, but worsens against guidance alone in2/3. Dropout alone0.306184 is mixed; the combined effect is not consistent improvement over its components.',
    'Shifted attention×error+dropout0.276301 beats aligned0.296338 in all3 seeds. Shifted also has better crop mean0.200635 vs aligned0.254315 and better global PSNR/SSIM/LPIPS means. This contradicts attributing the gain to the correct spatial placement of the tested attention map; it does not identify why the shifted control helps.',
    'Aligned combined crop mean0.254315 is worse than both zero controls0.230213/0.249520 and guidance alone0.243341. The important-region hypothesis is not supported by these selected structural crops. Human/task-level importance remains unmeasured.','',
    '## Consistency fallback',
    'Consistency alone whole DreamSim0.286732 improves over its first zero control0.308437 but slightly worsens against the repeat0.285109. Its crop mean0.214693 is slightly lower than both controls0.234649/0.216256, but this is not evidence that the difference is statistically reliable or semantically meaningful.',
    'Consistency+attention whole0.308862/crop0.251833 is worse than consistency alone0.286732/0.214693, attention alone0.303200/0.231090 and the repeated zero control0.285109/0.216256. This does not rescue the FSGR attention claim.','',
    '## Interpretation',
    'The first-seed positive did not become a robust method result. Ordinary repeat trajectories vary substantially; preserve both repeats and all three seeds. Do not present one selected repeat as the definitive baseline or call small differences equivalent.',
    'The t04 dropout transport stage remains prepared and unsubmitted because the complete validation screen failed. The fallback ran automatically as declared, and all15 fits completed. No more GPU training is queued by this batch.',
    'These are controlled exploratory results for two specific guidance/regularization designs on one capture. They do not prove that every possible FSGR formulation fails. Current evidence is suitable for an honest sensitivity/failure analysis; it does not support claiming a reliable positive FSGR reconstruction method.','',
    '## Paired comparisons', 'Negative delta favors the candidate; all per-view values are in RESULTS.json.','']
for c in contrasts:lines.append(f'- {c["cohort"]}, {c["candidate"]} vs {c["control"]}: mean whole delta{c["whole_mean_delta"]:+.6f}, crop delta{c["crop_mean_delta"]:+.6f}; whole improves in{c["seeds_improved"]}/3 seeds.')
(OUT/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(cases=len(rows),crop_pairs=180,panels=30,output=str(OUT/'index.html'))))
