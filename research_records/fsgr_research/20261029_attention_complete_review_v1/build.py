from pathlib import Path
from collections import defaultdict
import datetime, hashlib, html, json, os, shutil, statistics

from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())
sources, rows, crops = [], [], []
regions = read(OUT/'EXPLORATORY_REGIONS.json')
boxes = {r['stem']: tuple(r['box_xyxy_pixels']) for r in regions['regions']}
for capture, tag, name in [
    ('t02', '20261028_t02_heldout_attention_ablation_v1', 'ATTENTION_ABLATION_RESULTS.json'),
    ('t02', '20261028_t02_attention_followup_v1', 'FOLLOWUP_RESULTS.json'),
    ('t02', '20261028_t02_quota_attention_v2', 'FOLLOWUP_RESULTS.json'),
    ('t04', '20261028_t04_attention_transport_v1', 'ATTENTION_ABLATION_RESULTS.json')]:
    p = BASE/tag/name
    sources.append(dict(path=str(p), sha256=sha(p)))
    for r in read(p)['rows']:
        assert r['status'] == 'complete' and not r['failures']
        r = dict(r, capture=capture)
        task = r['task']; directory = Path(task['case'])/task['arm']
        metric = directory/'validation/metrics_dreamsim.json'
        d = read(metric)
        assert not d['reporting_test_scored'] and d['num_images'] == (5 if capture == 't02' else 15)
        sources.append(dict(path=str(metric), sha256=sha(metric)))
        for v in r['per_image']:
            stem = v['image_stem']
            for kind in ['gt', 'pred']:
                original = directory/'validation/pairs'/f'{kind}_{stem}.png'
                assert sha(original) == v['ground_truth_sha256' if kind == 'gt' else 'prediction_sha256']
                key = f'{capture}/reference/{stem}' if kind == 'gt' else f'{capture}/s{task["seed"]}/{task["arm"]}/{stem}'
                target = OUT/'images'/(key+'.png')
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    try: os.link(original, target)
                    except OSError: shutil.copy2(original, target)
                assert sha(target) == sha(original)
                if capture == 't02':
                    target = OUT/'crops'/(key+'.png'); target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists(): Image.open(original).crop(boxes[stem]).save(target)
        rows.append(r)
for tag in ['20261028_t02_structural_crops_baseline_v1', '20261028_t02_structural_crops_quota_v1']:
    p = BASE/tag/'ROI_RESULTS.json'; d = read(p)
    assert d['completed'] == d['expected'] and not d['human_verified'] and not d['reporting_test_scored']
    sources.append(dict(path=str(p), sha256=sha(p)))
    crops += d['rows']
assert len(rows) == 72 and len(crops) == 54
crop_by = {(r['task']['seed'], r['task']['arm']): r for r in crops}
groups = defaultdict(list)
for r in rows: groups[(r['capture'], r['task']['arm'])].append(r)
summary = []
for (capture, arm), rr in groups.items():
    assert len(rr) == 3
    s = dict(capture=capture, arm=arm, seeds=[r['task']['seed'] for r in rr],
        whole={k: statistics.mean(r['aggregate'][k] for r in rr) for k in ['dreamsim','psnr','ssim','lpips']},
        seed_dreamsim=[r['aggregate']['dreamsim'] for r in rr],
        gaussian_mean=statistics.mean(r['final_gaussians'] for r in rr),
        seconds_mean=statistics.mean(r['seconds'] for r in rr))
    if capture == 't02':
        cr = [crop_by[(r['task']['seed'],arm)] for r in rr]
        s['crop'] = {k: statistics.mean(r['aggregate'][k] for r in cr) for k in ['dreamsim','psnr','ssim','lpips','gradient_mae']}
    summary.append(s)
by = {(s['capture'],s['arm']):s for s in summary}
contrasts = []
for seed in [42,43,44]:
    get = lambda a: next(r for r in rows if r['capture']=='t02' and r['task']==dict(seed=seed,arm=a,case=r['task']['case']))
    a,b=get('attention_error_adc'),get('disabled')
    ca,cb=crop_by[(seed,'attention_error_adc')],crop_by[(seed,'disabled')]
    per=[]
    for av,bv,ac,bc in zip(sorted(a['per_image'],key=lambda v:v['image_stem']),sorted(b['per_image'],key=lambda v:v['image_stem']),sorted(ca['per_region'],key=lambda v:v['stem']),sorted(cb['per_region'],key=lambda v:v['stem'])):
        assert av['image_stem']==bv['image_stem']==ac['stem']==bc['stem']
        assert av['ground_truth_sha256']==bv['ground_truth_sha256']==ac['gt_sha256']==bc['gt_sha256']
        per.append(dict(stem=ac['stem'],whole_delta=av['dreamsim']-bv['dreamsim'],crop_delta=ac['dreamsim']-bc['dreamsim']))
    contrasts.append(dict(seed=seed,whole_delta=a['aggregate']['dreamsim']-b['aggregate']['dreamsim'],
        crop_delta=ca['aggregate']['dreamsim']-cb['aggregate']['dreamsim'],per_view=per))
result=dict(built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,crop_rows=crops,
    summary=summary,sources=sources,attention_error_vs_disabled=contrasts,
    human_verified=False,reporting_test_scored=False,significance_claim=False,
    notes='Validation-selected exploratory crops. Two captures of one campus, not two independent scenes. All seeds/views retained.')
(OUT/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')

fig,ax=plt.subplots(figsize=(8,4))
for i,c in enumerate(contrasts):
    ax.plot([0,1],[c['whole_delta'],c['crop_delta']],marker='o',label=f'Seed {c["seed"]}')
ax.axhline(0,color='black',lw=1); ax.set_xticks([0,1],['Whole image','Fixed structural crop'])
ax.set_ylabel('DreamSim difference vs disabled\nNegative favors attention × error')
ax.set_title('Local and global effects differ across seeds');ax.legend();fig.tight_layout()
fig.savefig(OUT/'local_global.png',dpi=170);plt.close(fig)

font=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',16)
panel_list=[]
for capture in ['t02','t04']:
    stems=sorted({v['image_stem'] for r in rows if r['capture']==capture for v in r['per_image']})
    for seed in [42,43,44]:
        for stem in stems:
            arms=['native','disabled','attention_adc','attention_error_adc']
            keys=[f'{capture}/reference/{stem}']+[f'{capture}/s{seed}/{a}/{stem}' for a in arms]
            canvas=Image.new('RGB',(1800,560 if capture=='t02' else 335),'#f4f6fa');draw=ImageDraw.Draw(canvas)
            draw.text((10,5),f'{capture}, seed{seed}, {stem}: exact source images linked in the viewer',font=font,fill='black')
            for i,(key,label) in enumerate(zip(keys,['Reference']+arms)):
                draw.text((i*360+6,32),label,font=font,fill='black')
                im=Image.open(OUT/'images'/(key+'.png')).convert('RGB');im.thumbnail((350,265));canvas.paste(im,(i*360+5,60))
                if capture=='t02':
                    im=Image.open(OUT/'crops'/(key+'.png')).convert('RGB');im.thumbnail((350,210));canvas.paste(im,(i*360+5,340))
            target=OUT/'panels'/f'{capture}_s{seed}_{stem}.png';target.parent.mkdir(exist_ok=True)
            canvas.save(target);panel_list.append(str(target.relative_to(OUT)))

def table(capture):
    lines=['<table><tr><th>Method</th><th>Whole DreamSim ↓</th><th>Crop DreamSim ↓</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>Mean Gaussians</th></tr>']
    for s in summary:
        if s['capture']!=capture:continue
        crop=f'{s["crop"]["dreamsim"]:.5f}' if 'crop' in s else 'not scored'
        lines.append(f'<tr><td>{s["arm"]}</td><td>{s["whole"]["dreamsim"]:.5f}</td><td>{crop}</td><td>{s["whole"]["psnr"]:.3f}</td><td>{s["whole"]["ssim"]:.4f}</td><td>{s["whole"]["lpips"]:.4f}</td><td>{s["gaussian_mean"]:,.0f}</td></tr>')
    return ''.join(lines)+'</table>'

page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FSGR: complete attention results</title>
<style>body{font:16px/1.5 system-ui;color:#183047;max-width:1500px;margin:auto;padding:20px;background:#f5f7fa}p{max-width:1000px}select{font:inherit;margin:5px;padding:6px}.notice{background:#fff0c9;padding:14px}.scroll{overflow:auto}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px}figure{margin:0;background:white;padding:10px}img{width:100%;height:auto}figcaption{font-size:14px}.plot{max-width:800px}</style>
<h1>What happened when we tested attention guidance?</h1>
<p>This snapshot contains all72 completed held-out fits: 54 on t02 and18 on t04. Each method uses three seeds. A seed changes random initialization and training sampling. Differences across seeds help show how repeatable a result is.</p>
<p class="notice">The early positive result did not become a reliable general improvement. t02 attention has mixed effects, and on t04 static attention worsens DreamSim in every seed. Shifted attention controls sometimes do better than aligned maps, so these experiments do not show that the attention identifies semantically important regions.</p>
<h2>Your important-detail hypothesis</h2><p>For attention×error on t02, mean crop DreamSim improves from0.20565 to0.20050 versus disabled guidance, while whole-image DreamSim worsens from0.28063 to0.28943. The crop gain occurs in two of three seeds. This is limited exploratory support for a local/global tradeoff. Static attention alone worsens the crop mean. The five rectangles were selected by AI from references after reading global scores; they are not independent human importance annotations. Crop and whole-image scores assess different inputs and should not be directly subtracted.</p>
<img class="plot" src="local_global.png" alt="Separate seed differences for whole-image and crop scores">
<h2>How to read the experiment</h2><p>A Gaussian is a small translucent 3D blob. Training adjusts the blobs to reproduce photographs. Densification splits or copies blobs to add detail. Attention changes which image areas encourage that growth. The quota experiment holds the native candidate count fixed within each growth event while changing the chosen locations. It does not force independently trained models to end with equal blob counts.</p>
<p>t02 uses85 training images and five validation targets; t04 uses255 training images and15 validation targets. All validation and reserved reporting images are excluded from both reconstruction training and VGGT teacher image contexts. The10 and30 reserved reporting views remain unscored. Both captures are from one campus.</p>
<h2>t02: all methods, three-seed means</h2><div class="scroll">TABLE02</div>
<h2>t04: locked original-method transport test</h2><div class="scroll">TABLE04</div>
<p>Lower DreamSim/LPIPS is better; higher PSNR/SSIM is better. The crop column uses the same five rectangles for every t02 method. Other crop metrics, all per-view/per-seed values, runtimes and source hashes are in <a href="RESULTS.json">RESULTS.json</a>. No significance or statistical-equivalence claim is made.</p>
<h2>Inspect every held-out prediction</h2><label>Capture<select id="capture"><option>t02</option><option>t04</option></select></label><label>Seed<select id="seed"><option>42</option><option>43</option><option>44</option></select></label><label>View<select id="view"></select></label><label>Display<select id="mode"><option value="images">Whole image</option><option value="crops">Fixed t02 crop</option></select></label><div id="grid" class="grid"></div>
<h2>What changes next?</h2><p>A new, fixed dropout experiment separately tests regularization alone, attention×error alone, their combination and repeated zero-rate controls. Dropout temporarily hides some blobs during training; evaluation renders all blobs. This tests whether regularization reduces obstructing artifacts. It is an experiment, with no positive outcome yet. Existing negative and mixed results remain part of the record.</p>
<p><a href="FINDINGS.md">Detailed interpretation</a>. These are image-fidelity results, not measured 3D surface accuracy or verified readability. Author information and independent human review remain pending.</p>
<script>const D=DATA;const C=document.querySelector('#capture'),S=document.querySelector('#seed'),V=document.querySelector('#view'),M=document.querySelector('#mode'),G=document.querySelector('#grid');
function views(){let old=V.value;V.replaceChildren();let stems=[...new Set(D.rows.filter(r=>r.capture===C.value).flatMap(r=>r.per_image.map(v=>v.image_stem)))].sort();for(let stem of stems){let o=document.createElement('option');o.value=o.textContent=stem;V.append(o)}if(stems.includes(old))V.value=old;M.options[1].disabled=C.value==='t04';if(C.value==='t04')M.value='images';show()}
function show(){G.replaceChildren();let capture=C.value,stem=V.value;function card(label,key,description){let f=document.createElement('figure'),a=document.createElement('a'),im=document.createElement('img'),c=document.createElement('figcaption');a.href=M.value+'/'+key+'.png';im.src=a.href;im.alt=label+' '+stem;a.append(im);c.textContent=label+' — '+description;f.append(a,c);G.append(f)}card('Reference',`${capture}/reference/${stem}`,'identical source pixels for all methods');for(let r of D.rows.filter(r=>r.capture===capture&&r.task.seed===Number(S.value))){let v=r.per_image.find(v=>v.image_stem===stem),crop=D.crop_rows.find(c=>c.task.arm===r.task.arm&&c.task.seed===r.task.seed)?.per_region.find(c=>c.stem===stem);card(r.task.arm,`${capture}/s${r.task.seed}/${r.task.arm}/${stem}`,'whole DreamSim '+v.dreamsim.toFixed(5)+(capture==='t02'&&crop?'; crop '+crop.dreamsim.toFixed(5):''))}}
C.addEventListener('change',views);[S,V,M].forEach(e=>e.addEventListener('change',show));views();</script>'''
small_data={k:result[k] for k in ['rows','crop_rows']}
page=page.replace('TABLE02',table('t02')).replace('TABLE04',table('t04')).replace('const D=DATA;', 'const D='+json.dumps(small_data).replace('</','<\\/')+';')
(OUT/'index.html').write_text(page)
lines=['# Completed attention, quota and transport review', '',f'Built {result["built_utc"]}. All72 held-out fits and270 fixed-crop pairs completed.', '',
    'All quota count invariants pass across18 runs,136 growth events each; uniform changes zero native selections.',
    'Quota attention mean0.293287 versus quota uniform0.280036. Shifted quota attention0.271641 is better than aligned0.293287 in all three seeds. Quota steering does not rescue the aligned-attention hypothesis.',
    'On t04, native0.406395, disabled0.415200, attention0.434901, error0.409522, attention×error0.411316, shifted product0.396632. Aligned static attention is worse than native in all three seeds; shifted product is better than aligned product in all three.',
    't02 attention×error crop mean0.200496 vs disabled0.205654; LPIPS0.334196 vs0.342182. Whole-image DreamSim0.289431 vs0.280632. Crop DS improves in two of three seeds, with small aggregate gain and no statistical significance claim.',
    'The fixed crop comparison was declared before crop scoring, after earlier whole-image results and qualitative review. It is exploratory, not preregistered independent importance evidence.',
    'The original native/disabled controls remain separate because their optimization trajectories differ numerically. No claim that the entire difference is an architectural benefit.',
    'Both captures share one campus. Held-out teacher/student RGB isolation is enforced; reporting images remain unscored.',
    '', '## Per-seed local/global deltas against disabled', '']
for c in contrasts:lines.append(f'- Seed{c["seed"]}: whole {c["whole_delta"]:+.6f}; crop {c["crop_delta"]:+.6f}.')
(OUT/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(cases=len(rows),crop_cases=len(crops),panels=len(panel_list),output=str(OUT/'index.html'))))
