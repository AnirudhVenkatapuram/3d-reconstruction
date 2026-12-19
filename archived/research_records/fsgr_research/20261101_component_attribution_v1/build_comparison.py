"""Matched-validation VGGT-pose reference versus completed WRIVA-pose models."""
from pathlib import Path
import collections,csv,hashlib,json,shutil,statistics
from PIL import Image,ImageDraw,ImageFont

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
OUT=Path(__file__).resolve().parent
REFERENCE=ROOT/'20261101_vggt_validation_reference_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')


def build():
    if (OUT/'PIPELINE_COMPARISONS.json').exists() and not (OUT/'BUILD_RECOVERY.json').exists():raise RuntimeError('Preserve comparison')
    ref=read(REFERENCE/'RESULTS.json');assert ref['completed']==12
    inputs={str(REFERENCE/'RESULTS.json'):sha(REFERENCE/'RESULTS.json')};baselines={}
    for row in ref['rows']:
        t=row['task'];m=row['metrics'];assert m['step']==29999 and m['reporting_test_scored'] is False
        env=read(Path(t['source'])/'environment.json');assert 'A6000' in str(env['gpu'])
        baselines[(t['capture'],t['protocol'],t['seed'])]=dict(task=t,metrics=m,directory=str(Path(t['case'])/t['arm']))
    catalog={}
    def add(directory,capture,protocol,seed,arm,cohort,role):
        directory=Path(directory).resolve();key=str(directory)
        if key in catalog:return
        metric=directory/'validation/metrics_dreamsim.json'
        if not metric.exists():return
        m=read(metric);assert m['step']==29999 and m['reporting_test_scored'] is False
        inputs[str(metric)]=sha(metric)
        catalog[key]=dict(directory=key,capture=capture,protocol=protocol,seed=seed,arm=arm,cohort=cohort,role=role,metrics=m)
    old=ROOT/'20261030_native_win_inventory_v1/COMPARISONS.json';inputs[str(old)]=sha(old)
    for r in read(old)['rows']:
        add(r['candidate'],r['capture'],r['protocol'],r['seed'],r['arm'],r['cohort'],r['kind'])
        add(r['native'],r['capture'],r['protocol'],r['seed'],'native',r['cohort']+'_native','native_wriva')
    completed=ROOT/'20261029_remaining_tests_campaign_v1/RESULTS.json';inputs[str(completed)]=sha(completed);results=read(completed);assert results['completed']==78
    for r in results['rows']:
        if r['budget']!=100:continue
        cohort=r['study']+('_'+r['protocol'] if r['study'].startswith('feature') else '')
        add(r['output'],r['capture'],r['protocol'],r['seed'],r['arm'],cohort,'native_wriva' if r['arm']=='native' else 'FSGR_variant_or_control')
    rows=[]
    for r in catalog.values():
        base=baselines[(r['capture'],r['protocol'],r['seed'])];b=base['metrics'];by={x['image_stem']:x for x in b['per_image']}
        assert set(by)=={x['image_stem'] for x in r['metrics']['per_image']}
        matched=[]
        for x in r['metrics']['per_image']:
            y=by[x['image_stem']];assert x['ground_truth_sha256']==y['ground_truth_sha256'] and x['source_sha256']==y['source_sha256']
            matched.append(dict(stem=x['image_stem'],wriva_candidate=x['dreamsim'],vggt_native=y['dreamsim'],delta=x['dreamsim']-y['dreamsim']))
        rows.append(dict(capture=r['capture'],protocol=r['protocol'],seed=r['seed'],arm=r['arm'],cohort=r['cohort'],role=r['role'],
            directory=r['directory'],vggt_directory=base['directory'],candidate=r['metrics']['aggregate'],vggt_native=b['aggregate'],
            beats_vggt=r['metrics']['aggregate']['dreamsim']<b['aggregate']['dreamsim'],view_pairs_better=sum(x['delta']<0 for x in matched),per_view=matched))
    grouped=collections.defaultdict(list)
    for r in rows:grouped[(r['capture'],r['protocol'],r['cohort'],r['arm'])].append(r)
    summary=[]
    for key,rs in grouped.items():
        summary.append(dict(capture=key[0],protocol=key[1],cohort=key[2],arm=key[3],seeds=len(rs),
            candidate=statistics.mean(r['candidate']['dreamsim'] for r in rs),vggt_native=statistics.mean(r['vggt_native']['dreamsim'] for r in rs),
            seeds_better=sum(r['beats_vggt'] for r in rs),view_pairs_better=sum(r['view_pairs_better'] for r in rs),view_pairs=sum(len(r['per_view']) for r in rs)))
    write(OUT/'PIPELINE_COMPARISONS.json',dict(rows=rows,summary=summary,input_sha256=inputs,reference=ref,reporting_test_scored=False,
        scope='Identical validation RGB/identities,30k fitting,A6000,matched training seed and exposure; camera sources differ. VGGT calibration is target-assisted; FSGR teacher contexts are training-only. No original-3DGS or VGGT-point-initialization claim.',
        original78_complete=True,causal_guidance_claim=False))
    fields=['capture','protocol','cohort','arm','seeds','candidate','vggt_native','seeds_better','view_pairs_better','view_pairs']
    with (OUT/'all_pipeline_comparisons.csv').open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(summary)
    (OUT/'images').mkdir(exist_ok=True);(OUT/'panels').mkdir(exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',16)
    att=read(ROOT/'20261029_attention_complete_review_v1/RESULTS.json')['rows']
    dense=read(ROOT/'20261028_t02_global_attention_ablation_v1/ATTENTION_ABLATION_RESULTS.json')['rows']
    feature=read(ROOT/'20261029_t02_feature_budget_completion_v1/RESULTS.json')['rows']
    groups={}
    def original_row(rs,arm,seed,capture=None):
        r=next(r for r in rs if r['task']['arm']==arm and r['task']['seed']==seed and (capture is None or r.get('capture')==capture))
        return Path(r['task']['case'])/arm
    specs=[('t02_heldout','t02','heldout',[42,43,44],['native','quota_uniform','quota_error','quota_shifted']),
           ('t04_heldout','t04','heldout',[42,43,44],['native','shifted_attention_error_adc']),
           ('t02_dense_feature','t02','reconstruction',[42],['native','feature_b1e5','full_b1e6']),
           ('t02_dense_attention','t02','reconstruction',[42,43,44],['native','attention_error_adc']),
           ('t04_dense_reference','t04','reconstruction',[42,43,44],[])]
    for group,capture,protocol,seeds,arms in specs:
        entries=[];views=None
        for seed in seeds:
            b=baselines[(capture,protocol,seed)];directories=[('VGGT poses + native Splatfacto',Path(b['directory']))]
            for arm in arms:
                if group=='t02_dense_feature':
                    task=next(r['task'] for r in feature if r['task']['case']=='reconstruction_100' and r['task']['arm']==arm)
                    plan=read(ROOT/'20261029_t02_feature_budget_completion_v1/PLAN.json');directory=Path(plan['cases'][task['case']])/arm
                elif group=='t02_dense_attention':directory=original_row(dense,arm,seed)
                else:directory=original_row(att,arm,seed,capture)
                directories.append(('WRIVA poses + '+arm,directory))
            for label,directory in directories:
                m=read(directory/'validation/metrics_dreamsim.json');images={};scores={}
                views=sorted(x['image_stem'] for x in m['per_image'])
                for x in m['per_image']:
                    stem=x['image_stem'];source=directory/'validation/pairs'/f'pred_{stem}.png';assert sha(source)==x['prediction_sha256']
                    safe_label=label.replace(' ','_').replace('+','_');target=OUT/'images'/f'{group}_s{seed}_{safe_label}_{stem}.png';shutil.copyfile(source,target)
                    images[stem]='images/'+target.name;scores[stem]=x['dreamsim']
                    gt=OUT/'images'/f'{capture}_{stem}_gt.png'
                    if not gt.exists():shutil.copyfile(directory/'validation/pairs'/f'gt_{stem}.png',gt)
                    assert sha(gt)==x['ground_truth_sha256']
                entries.append(dict(seed=seed,label=label,aggregate=m['aggregate'],images=images,scores=scores))
        groups[group]=dict(capture=capture,protocol=protocol,seeds=seeds,views=views,rows=entries)
    def panel(group,seed,stem):
        g=groups[group];rs=[r for r in g['rows'] if r['seed']==seed];cards=[('Reference','images/'+g['capture']+'_'+stem+'_gt.png')]+[(r['label'],r['images'][stem]) for r in rs]
        image=Image.new('RGB',(400*len(cards),350),'white');draw=ImageDraw.Draw(image)
        for i,(label,path) in enumerate(cards):
            im=Image.open(OUT/path);im.thumbnail((396,297));image.paste(im,(400*i,45));draw.text((400*i+3,5),label.replace(' + ','\n'),fill='black',font=font)
        image.save(OUT/'panels'/f'{group}_s{seed}_{stem}.png')
    for group in ['t02_heldout','t02_dense_feature','t02_dense_attention']:
        for stem in ['image_000055','image_000061']:panel(group,42,stem)
    for stem in [groups['t04_heldout']['views'][0],groups['t04_heldout']['views'][7]]:panel('t04_heldout',42,stem)
    # Representative rows have explicitly fixed cohorts, not a best-case search.
    keys=[('t02','heldout','heldout_attention_and_quota','native'),('t02','heldout','heldout_attention_and_quota','quota_error'),
          ('t02','heldout','heldout_attention_and_quota','quota_shifted'),('t04','heldout','heldout_attention_and_quota','shifted_attention_error_adc'),
          ('t02','reconstruction','feature_budget','feature_b1e5')]
    # Rows' native catalog is deduplicated; use direct fixed values for readable
    # native columns from the exact matching source cohorts.
    main=[]
    for capture,protocol,cohort,arm in keys:
        if arm=='native':
            rr=[r for r in att if r['capture']==capture and r['task']['arm']=='native'];candidate=statistics.mean(r['aggregate']['dreamsim'] for r in rr)
            v=statistics.mean(baselines[(capture,protocol,s)]['metrics']['aggregate']['dreamsim'] for s in [42,43,44]);main.append(dict(capture=capture,protocol=protocol,arm='native WRIVA reference',candidate=candidate,vggt_native=v,seeds=3));continue
        if cohort=='feature_budget':
            rs=[r for r in rows if r['capture']==capture and r['protocol']==protocol and r['cohort'].startswith('feature_budget_'+protocol) and r['arm']==arm]
        else:rs=[r for r in rows if r['capture']==capture and r['protocol']==protocol and r['cohort']==cohort and r['arm']==arm]
        assert rs,(capture,protocol,cohort,arm)
        main.append(dict(capture=capture,protocol=protocol,arm=arm,candidate=statistics.mean(r['candidate']['dreamsim'] for r in rs),vggt_native=statistics.mean(r['vggt_native']['dreamsim'] for r in rs),seeds=len(rs)))
    write(OUT/'MAIN_COMPARISONS.json',main);write(OUT/'VIEWER_DATA.json',groups)
    table=''.join(f'<tr><td>{r["capture"]} / {r["protocol"]}</td><td>{r["arm"]}</td><td>{r["seeds"]}</td><td>{r["candidate"]:.6f}</td><td>{r["vggt_native"]:.6f}</td></tr>' for r in main)
    page=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FSGR component attribution and VGGT comparison</title><style>body{font:17px/1.5 system-ui;color:#183047;max-width:1600px;margin:auto;padding:22px;background:#f4f6fa}h1,h2{line-height:1.2}p{max-width:1100px}.note{background:#dceaf7;border-left:5px solid #487caa;padding:16px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}figure{margin:0;padding:10px;background:white}img{max-width:100%;height:auto}figure img{width:100%}select{font:inherit;padding:7px;margin:5px;max-width:100%}.scroll{overflow:auto}table{border-collapse:collapse}td,th{padding:9px;text-align:left;border-bottom:1px solid #bdcad8}</style>
<h1>Where FSGR beats native, and whether it beats VGGT + 3DGS</h1><p class="note"><b>Some WRIVA-pose FSGR variants beat VGGT-pose Splatfacto on matched heldout validation images.</b> Plain WRIVA-pose native also beats VGGT-pose native here. The camera-source advantage cannot be assigned to FSGR. The recent dense feature-only winner does not beat the VGGT pipeline on its matching seed.</p>
<p>The renderer is Nerfstudio Splatfacto, our3DGS implementation. This comparison uses existing random50k initializations and VGGT camera poses, not VGGT point-cloud initialization or a separately trained original-3DGS implementation. All12 baseline checkpoints are A6000/final30k and were rendered read-only on the exact5/15 Paper2 validation identities. The old Paper1 test averages were not substituted.</p>
<div class="scroll"><table><tr><th>Capture/protocol</th><th>WRIVA-pose variant/reference</th><th>Seeds</th><th>Variant DreamSim ↓</th><th>VGGT-pose native ↓</th></tr>TABLE</table></div>
<p>These rows use named, fixed cohorts. The full CSV retains all completed eligible variants and controls, including negative comparisons. Different training runs can vary substantially; comparison with both contemporaneous native and guidance-disabled repeats remains necessary before component attribution.</p>
<h2>Important exposure distinction</h2><p>Heldout renderer training excludes validation and reserved reporting RGB. Dense recreation intentionally includes them. VGGT camera estimation in Paper1 uses support plus fixed validation/reporting images for calibration in both tracks; its cameras are target-assisted. FSGR's frozen teacher contexts use only its actual training RGB. This is a whole-pipeline comparison with different pose sources and calibration exposure, not an isolated effect of guidance. Reserved reporting image scores were not used.</p>
<h2>Inspect matched views</h2><label>Study<select id="group"></select></label><label>Seed<select id="seed"></select></label><label>View<select id="view"></select></label><p id="scope"></p><div class="grid" id="grid"></div>
<h2>The completed78-run block</h2><p>All78 fits completed. At85 heldout training images, native0.267265 beats feature-only0.345402/0.310540 and Full0.300049/0.358219. At43 images, feature-only1e-6 gives0.302607 versus native0.303956/disabled0.303334, a small one-seed difference. At22 images, feature-only0.362899 and Full0.366969 worsen versus native0.356147. Dense feature1e-5 gives0.131483 versus its native0.148918, but improves only061 while worsening the other4 views. These are not robust Full-FSGR or sample-efficiency conclusions.</p>
<h2>New ablations now running</h2><p>Two shared-state growth cohorts (t02/t04,30 fits each) add true native and native-repeat arms, wrapper repeats, uniform/error/aligned/shifted quotas and no-dropout threshold controls. A separate32-fit component block fills weighted-L1+feature and density+feature interaction gaps with zero-feature repeats, and replicates locked feature-only1e-5 at seeds43/44 in both exposure tracks. Full-state/RGB/loss and allocation correctness gates precede full fits. All failed or negative outcomes remain recorded; no automatic positive method claim.</p>
<p><a href="PIPELINE_COMPARISONS.json">Every pipeline comparison and provenance</a> · <a href="all_pipeline_comparisons.csv">All aggregate comparisons CSV</a> · <a href="../20261029_remaining_tests_campaign_v1/RESULTS.md">All78 completed component results</a> · <a href="PROTOCOL.md">New protocol</a> · <a href="FINDINGS.md">Findings and limits</a></p>
<script>const D=DATA,E=id=>document.getElementById(id);for(let g of Object.keys(D))E('group').add(new Option(g,g));function options(e,v){let old=e.value;e.replaceChildren(...v.map(x=>new Option(x,x)));if(v.map(String).includes(old))e.value=old}function card(label,src){let f=document.createElement('figure'),c=document.createElement('figcaption'),a=document.createElement('a'),im=document.createElement('img');c.textContent=label;a.href=src;im.src=src;im.alt=label;a.append(im);f.append(c,a);return f}function show(){let g=D[E('group').value],s=+E('seed').value,v=E('view').value;E('grid').replaceChildren(card('Reference','images/'+g.capture+'_'+v+'_gt.png'));for(let r of g.rows.filter(r=>r.seed===s))E('grid').append(card(r.label+' • DreamSim '+r.scores[v].toFixed(5),r.images[v]));E('scope').textContent=g.protocol==='heldout'?'Heldout renderer views; VGGT camera estimation remains target-assisted.':'Dense recreation: evaluation photographs intentionally included in renderer fitting.'}function selectGroup(){let g=D[E('group').value];options(E('seed'),g.seeds);options(E('view'),g.views);show()}E('group').onchange=selectGroup;E('seed').onchange=show;E('view').onchange=show;selectGroup();</script></html>'''
    (OUT/'index.html').write_text(page.replace('TABLE',table).replace('DATA',json.dumps(groups)))
    write(OUT/'REFERENCE_AUDIT.json',dict(baselines=12,matched_gt_pixels=True,all_checkpoints_final29999=True,source_checkpoints_updated=False,
        eligible_model_outputs=len(rows),input_sha256=inputs,source_sha256=sha(__file__),reporting_test_scored=False))
    print(json.dumps(dict(report=str(OUT/'index.html'),eligible_outputs=len(rows),main=main)))


if __name__=='__main__':build()
