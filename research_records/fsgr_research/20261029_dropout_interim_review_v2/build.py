from pathlib import Path
import datetime,hashlib,html,json,os,shutil
from PIL import Image,ImageDraw,ImageFont

OUT=Path(__file__).resolve().parent
STAGE=OUT.parent/'20261029_t02_dropout_attention_v1'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=read(STAGE/'PLAN.json');receipt=read(STAGE/'execution.json')
assert sha(STAGE/'PLAN.json')==receipt['plan_sha256']
regions=read(OUT/'EXPLORATORY_REGIONS.json');boxes={r['stem']:tuple(r['box_xyxy_pixels']) for r in regions['regions']}
rows=[];sources=[dict(path=str(STAGE/'PLAN.json'),sha256=sha(STAGE/'PLAN.json'))]
for task in plan['tasks']:
    directory=Path(task['case'])/task['arm'];m=directory/'validation/metrics_dreamsim.json'
    row=dict(task=task,status='pending',failures={p.name:read(p) for p in directory.glob('*FAILURE.json')})
    if m.exists() and (directory/'DROPOUT_AUDIT.json').exists() and (directory/'component_audit.json').exists():
        metric=read(m);a=read(directory/'component_audit.json');drop=read(directory/'DROPOUT_AUDIT.json')
        assert a['status']=='passed' and a['iterations']==30000 and not metric['reporting_test_scored'] and metric['num_images']==5
        assert drop['active_training_renders']==(28999 if plan['arms'][task['arm']]['dropout'] else 0)
        for path in [m,directory/'component_audit.json',directory/'DROPOUT_AUDIT.json']:
            sources.append(dict(path=str(path),sha256=sha(path)))
        row.update(status='complete',aggregate=metric['aggregate'],per_image=metric['per_image'],gaussians=a['final_gaussians'],seconds=a['seconds'])
        for v in metric['per_image']:
            stem=v['image_stem']
            for kind in ['gt','pred']:
                original=directory/'validation/pairs'/f'{kind}_{stem}.png'
                assert sha(original)==v['ground_truth_sha256' if kind=='gt' else 'prediction_sha256']
                key=f'reference/{stem}' if kind=='gt' else f's{task["seed"]}/{task["arm"]}/{stem}'
                target=OUT/'images'/(key+'.png');target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    try:os.link(original,target)
                    except OSError:shutil.copy2(original,target)
                assert sha(original)==sha(target)
                crop=OUT/'crops'/(key+'.png');crop.parent.mkdir(parents=True,exist_ok=True)
                if not crop.exists():Image.open(original).crop(boxes[stem]).save(crop)
    rows.append(row)
roi=OUT.parent/'20261029_dropout_partial_crops_v1/ROI_RESULTS.json'
crop_rows=[]
if roi.exists():crop_rows=read(roi)['rows'];sources.append(dict(path=str(roi),sha256=sha(roi)))
comparisons=[]
for seed in [42,43,44]:
    by={r['task']['arm']:r for r in rows if r['task']['seed']==seed and r['status']=='complete'}
    if 'attention_error_drop' not in by:continue
    for control in ['drop_zero','drop_zero_repeat','drop_only','attention_error_zero']:
        if control not in by:continue
        a,b=by['attention_error_drop'],by[control];bv={v['image_stem']:v for v in b['per_image']}
        comparisons.append(dict(seed=seed,control=control,whole={k:a['aggregate'][k]-b['aggregate'][k] for k in ['dreamsim','psnr','ssim','lpips']},
            per_view=[dict(stem=v['image_stem'],dreamsim_delta=v['dreamsim']-bv[v['image_stem']]['dreamsim']) for v in a['per_image']]))
data=dict(built_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,crop_rows=crop_rows,comparisons=comparisons,sources=sources,
          completed=sum(r['status']=='complete' for r in rows),expected=15,human_verified=False,reporting_test_scored=False,
          publication_ready=False,automatic_method_promotion=False,scope='Dated partial validation snapshot; no best-seed or unbalanced-across-seed mean')
(OUT/'SNAPSHOT.json').write_text(json.dumps(data,indent=2)+'\n')
font=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',15)
(OUT/'panels').mkdir(exist_ok=True)
for seed in [42,43,44]:
    for stem in boxes:
        keys=[('Reference',f'reference/{stem}')]+[(a,f's{seed}/{a}/{stem}') for a in plan['arms']]
        im=Image.new('RGB',(1980,560),'#f4f6fa');draw=ImageDraw.Draw(im)
        draw.text((8,5),f't02 held-out seed{seed}, {stem}; whole image and same exploratory structural crop',font=font,fill='black')
        for i,(label,key) in enumerate(keys):
            x=i*330+5;draw.text((x,32),label,font=font,fill='black')
            path=OUT/'images'/(key+'.png')
            if path.exists():
                for folder,y,shape in [('images',60,(320,260)),('crops',340,(320,210))]:
                    tile=Image.open(OUT/folder/(key+'.png')).convert('RGB');tile.thumbnail(shape);im.paste(tile,(x,y))
            else:draw.text((x,90),'Pending endpoint',font=font,fill='black')
        im.save(OUT/'panels'/f's{seed}_{stem}.png')
table=['<tr><th>Seed</th><th>Arm</th><th>DreamSim ↓</th><th>Crop DreamSim ↓</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th></tr>']
for r in rows:
    t=r['task'];c=next((c for c in crop_rows if c['task']['arm']==t['arm'] and c['task']['seed']==t['seed']),None)
    values=[str(t['seed']),t['arm']]
    if r['status']=='complete':
        a=r['aggregate'];values += [f'{a["dreamsim"]:.5f}',f'{c["aggregate"]["dreamsim"]:.5f}' if c and c['status']=='complete' else 'pending',f'{a["psnr"]:.3f}',f'{a["ssim"]:.4f}',f'{a["lpips"]:.4f}']
    else:values += ['pending']*5
    table.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in values)+'</tr>')
doc='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FSGR dropout: partial results</title><style>body{font:16px/1.5 system-ui;max-width:1550px;margin:auto;padding:20px;background:#f3f6fa;color:#183047}p{max-width:1000px}select{font:inherit;padding:6px;margin:6px}.notice{background:#fff0c9;padding:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}figure{margin:0;background:white;padding:10px}img{width:100%;height:auto}figcaption{font-size:14px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}</style>
<h1>Does dropout make attention guidance more useful?</h1><p id="status"></p><p class="notice">Dated partial results. The complete first seed is encouraging for whole-image DreamSim, but one seed is insufficient to establish a reliable method improvement or publication-ready evidence. Remaining planned endpoints are shown explicitly. No method is selected from this snapshot.</p>
<p>Zero and zero-repeat are the same guidance-disabled recipe run separately. Drop-only temporarily hides10% of Gaussian blobs during training. Attention-error steers densification toward regions with high attention and reconstruction error. The combination applies both. Evaluation always renders every blob. VGGT feature loss and saliency-weighted L1 are off in these comparisons.</p>
<p>Training uses85 reference images; all15 validation/reporting targets are excluded from both student and teacher RGB. These are the same five validation views across all arms. The10 reporting views remain unscored. All runs use A6000 GPUs.</p>
<p>The fixed crop boxes are AI-defined exploratory regions, with unchanged coordinates for every arm. They do not establish human importance, readable text or correct 3D geometry. Crop and whole-image scores measure different inputs.</p>
<label>Seed<select id="seed"><option>42</option><option>43</option><option>44</option></select></label><label>View<select id="view">VIEWS</select></label><label>Display<select id="mode"><option value="images">Whole image</option><option value="crops">Structural crop</option></select></label><div id="grid" class="grid"></div>
<h2>Every planned endpoint</h2><div class="scroll"><table>TABLE</table></div><p><a href="SNAPSHOT.json">All per-view scores, contrasts and source hashes</a>. <a href="FINDINGS.md">Research interpretation</a>. No significance claim or automatic publication decision.</p>
<script>const D=DATA;const S=document.querySelector('#seed'),V=document.querySelector('#view'),M=document.querySelector('#mode'),G=document.querySelector('#grid');document.querySelector('#status').textContent=`${D.completed}/${D.expected} completed. Built ${D.built_utc}. This page does not update automatically.`;
function show(){G.replaceChildren();let stem=V.value;function card(label,key,note){let f=document.createElement('figure');if(key){let a=document.createElement('a'),im=document.createElement('img');a.href=M.value+'/'+key+'.png';im.src=a.href;im.alt=label+' '+stem;a.append(im);f.append(a)}let c=document.createElement('figcaption');c.textContent=label+' — '+note;f.append(c);G.append(f)}card('Reference',`reference/${stem}`,'identical target for all methods');for(let r of D.rows.filter(r=>r.task.seed===Number(S.value))){let v=r.per_image?.find(v=>v.image_stem===stem),c=D.crop_rows.find(c=>c.task.seed===r.task.seed&&c.task.arm===r.task.arm)?.per_region?.find(c=>c.stem===stem);card(r.task.arm,v?`s${r.task.seed}/${r.task.arm}/${stem}`:null,v?'whole DreamSim '+v.dreamsim.toFixed(5)+(c?'; crop '+c.dreamsim.toFixed(5):''):'pending')}}[S,V,M].forEach(e=>e.addEventListener('change',show));show();</script>'''
doc=doc.replace('VIEWS',''.join('<option>'+s+'</option>' for s in boxes)).replace('TABLE',''.join(table)).replace('const D=DATA;','const D='+json.dumps(data).replace('</','<\\/')+';')
(OUT/'index.html').write_text(doc)
lines=['# Dropout interaction: dated partial results','',f'{data["completed"]}/15 final endpoints available at {data["built_utc"]}.','',
       'Seed42 combined DreamSim0.259547 versus zero0.270604/repeat0.269326/guidance0.279918/dropout0.344082. Combined improves against each zero control on3/5views, but image055 regresses. PSNR andSSIM improve; LPIPS worsens against both zero controls. No across-seed claim yet.',
       'Dropout alone severely fails at055(DreamSim0.68294). Compare all views and controls. Positive first-seed DreamSim is a reason to complete replication, not to declare a publication-ready method.',
       'New primary-paper audit finds DropoutGS uses a full-render photometric loss plus full/dropout-render consistency. The current dropout study instead supervises a masked render with GT; it is a declared simpler adaptation, not a reproduction. A consistency-only addition is a separate possible mechanism if the current method fails replication.',
       '', '## Completed-seed contrasts','']
for c in comparisons:lines.append(f'- Seed{c["seed"]}, combined minus {c["control"]}: '+', '.join(f'{k}={v:+.6f}' for k,v in c['whole'].items()))
(OUT/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(completed=data['completed'],expected=15,crop_cases=len(crop_rows),output=str(OUT/'index.html'))))
