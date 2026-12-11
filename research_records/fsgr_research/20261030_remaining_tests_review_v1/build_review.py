"""Dated, integrity-checked snapshot; never replaces the pending final collector."""
from pathlib import Path
import collections,hashlib,importlib.util,json,shutil,statistics
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
OUT=Path(__file__).resolve().parent
CAMPAIGN=ROOT/'20261029_remaining_tests_campaign_v1'
HUMAN=ROOT/'20261029_paper2_human_review_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')


def human_review():
    files=sorted((HUMAN/'responses').glob('*.json'))
    if len(files)!=1:raise RuntimeError('This frozen snapshot expects exactly the single submitted review')
    response=read(files[0]);manifest=read(HUMAN/'MANIFEST.json')
    assert response['panels']==manifest['panels'] and response['references']==manifest['references']
    assert response['reporting_test_scored'] is False and response['ratings_prefilled'] is False
    private=read(HUMAN/'private_key.json');key={x['panel_id']+'_'+x['label']:x for x in private}
    history={x['key']:x for x in response['ratingHistory']}
    missing=[];all_rows=[];panels=collections.defaultdict(dict)
    for token,r in response['ratings'].items():
        meta=key[token];regions=response['regions'][meta['stem']]
        assert r['severity'] in ['0','1','2','3']
        assert [x['box'] for x in history[token]['regions']]==[x['box'] for x in regions]
        assert history[token]['rating']==r
        assert sha(meta['original'])==meta['sha256']
        for box in regions:
            x0,y0,x1,y1=box['box'];assert 0<=x0<x1<=1008 and 0<=y0<y1<=756
        for i in range(len(regions)):
            if r['clarity'].get(str(i),'') not in ['0','1','2','3']:missing.append(dict(token=token,region_number=i+1,stem=meta['stem']))
        assert not set(r['clarity'])-{str(i) for i in range(len(regions))}
        row=dict(token=token,seed=meta['seed'],stem=meta['stem'],arm=meta['arm'],severity=int(r['severity']),
            clarity={k:int(v) for k,v in r['clarity'].items() if v in ['0','1','2','3']},notes=r['notes'])
        all_rows.append(row);panels[(meta['seed'],meta['stem'])][meta['arm']]=row
    assert len(all_rows)==60 and len(panels)==15
    summary={};pair_rows=[];matched_cells=0
    for (seed,stem),arms in panels.items():
        assert len(arms)==4
        common=set.intersection(*(set(x['clarity']) for x in arms.values()));assert common
        matched_cells+=len(common)
        pair=dict(seed=seed,stem=stem,common_regions=sorted(common),methods={})
        for arm,row in arms.items():
            pair['methods'][arm]=dict(clarity=statistics.mean(row['clarity'][k] for k in common),severity=row['severity'])
        pair_rows.append(pair)
    for arm in sorted({r['arm'] for r in all_rows}):
        rows=[r for r in all_rows if r['arm']==arm]
        summary[arm]=dict(whole_severity_mean=statistics.mean(r['severity'] for r in rows),whole_count=len(rows),
            matched_view_equal_clarity=statistics.mean(p['methods'][arm]['clarity'] for p in pair_rows),
            provided_region_count=sum(len(r['clarity']) for r in rows))
    contrasts=[]
    for candidate,reference in [('attention_error_drop','native'),('shifted_attention_error_drop','native'),('shifted_attention_error_drop','disabled'),('shifted_attention_error_drop','attention_error_drop')]:
        delta=[p['methods'][candidate]['clarity']-p['methods'][reference]['clarity'] for p in pair_rows]
        contrasts.append(dict(candidate=candidate,reference=reference,mean_clarity_delta=statistics.mean(delta),
            wins=sum(x>1e-9 for x in delta),ties=sum(abs(x)<=1e-9 for x in delta),losses=sum(x< -1e-9 for x in delta),panels=15))
    result=dict(source=str(files[0]),source_sha256=sha(files[0]),manifest_sha256=sha(HUMAN/'MANIFEST.json'),key_sha256=sha(HUMAN/'private_key.json'),
        reviewer_count=1,prior_exposure=response['prior_exposure'],integrity_validated=True,whole_ratings=60,
        region_ratings=sum(len(r['clarity']) for r in all_rows),expected_region_ratings=144,missing=missing,
        regions=response['regions'],summary=summary,contrasts=contrasts,rows=all_rows,paired_panels=pair_rows,
        common_region_cells_per_method=matched_cells,common_region_ratings=4*matched_cells,
        reference_edits_after_ratings=sum(x['ratingsAlreadyStarted'] for x in response['regionEditHistory']),
        cohort='Earlier independently trained t02 heldout native/disabled/attention_error_drop/shifted_attention_error_drop; NOT the new paired-state or t04 fits.',
        primary_aggregation='Only region cells rated for all4 methods in the same seed/view; mean within view, then equal weight across15 seed/view panels. No blank value imputation.',
        independent_human_study=False,significance_claim=False,ratings_source='Human submission, not AI ratings')
    write(OUT/'HUMAN_REVIEW_ANALYSIS.json',result)
    return result


def build():
    if (OUT/'RESULTS.json').exists():raise RuntimeError('Preserve dated snapshot')
    (OUT/'images').mkdir();(OUT/'panels').mkdir()
    shutil.copyfile(CAMPAIGN/'DECLARATION.json',OUT/'DECLARATION.json')
    definition=importlib.util.spec_from_file_location('frozen_campaign_report',CAMPAIGN/'campaign_report.py')
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);module.CAMPAIGN=OUT;module.collect()
    results=read(OUT/'RESULTS.json');human=human_review();assert results['completed']==66
    rows=results['rows'];groups={};reference_hashes={}
    for row in rows:
        study=row['study']
        group=study if study in ['paired_shift','t04_replication'] else 'feature_'+row['protocol']+'_'+str(row['budget'])
        g=groups.setdefault(group,dict(rows=[],seeds=set(),views=set()))
        item=dict(arm=row['arm'],seed=row['seed'],status=row['status'],images={},scores={})
        if row['status']=='complete':
            item['aggregate']=row['aggregate'];item['scores']={r['image_stem']:r for r in row['per_image']}
            directory=Path(row['output'])/'validation/pairs'
            for r in row['per_image']:
                stem=r['image_stem'];key=(row['capture'],stem)
                if key not in reference_hashes:
                    target=OUT/'images'/f'{row["capture"]}_{stem}_gt.png';shutil.copyfile(directory/f'gt_{stem}.png',target)
                    reference_hashes[key]=r['ground_truth_sha256']
                assert reference_hashes[key]==r['ground_truth_sha256']
                target=OUT/'images'/f'{study}_{row["protocol"]}_{row["budget"]}_s{row["seed"]}_{row["arm"]}_{stem}.png'
                shutil.copyfile(directory/f'pred_{stem}.png',target)
                item['images'][stem]='images/'+target.name;g['views'].add(stem)
        g['seeds'].add(row['seed']);g['rows'].append(item);g['capture']=row['capture']
    for g in groups.values():g['seeds']=sorted(g['seeds']);g['views']=sorted(g['views'])
    # In groups with only the zero-feature completed endpoint, its reference
    # supplies the fixed evaluation views for all pending methods.
    plt.rcParams.update({'font.size':11})
    for study in ['paired_shift','t04_replication']:
        subset=[s for s in results['summary'] if s['study']==study];fig,ax=plt.subplots(figsize=(12,5))
        labels=[s['arm'] for s in subset];means=[s['mean']['dreamsim'] for s in subset]
        ax.bar(range(len(labels)),means,color='#5184a8')
        for i,label in enumerate(labels):
            values=[r['aggregate']['dreamsim'] for r in rows if r['study']==study and r['arm']==label and r['status']=='complete']
            ax.scatter([i-.09,i,i+.09],values,color='#152f48',s=25,zorder=3)
        ax.set_xticks(range(len(labels)),labels,rotation=35,ha='right');ax.set_ylabel('Whole-image DreamSim ↓');ax.set_ylim(0,.55)
        ax.set_title('Three seeds; dots are training runs, not independent scenes');fig.tight_layout();fig.savefig(OUT/'images'/f'{study}_scores.png',dpi=170);fig.savefig(OUT/f'{study}_scores.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4));names=['native','disabled','attention_error_drop','shifted_attention_error_drop']
    short=['Native','Disabled','Aligned+drop','Shifted+drop']
    for ax,metric,title in [(axes[0],'whole_severity_mean','Whole-image failure severity ↓'),(axes[1],'matched_view_equal_clarity','Important-region clarity ↑')]:
        ax.bar(short,[human['summary'][a][metric] for a in names],color=['#738495','#467f6c','#a96a53','#5b7aa8']);ax.set_ylim(0,3);ax.set_title(title);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('One human review of EARLIER models; ordinal means, not significance');fig.tight_layout();fig.savefig(OUT/'images/human_review.png',dpi=170);plt.close(fig)
    font=ImageFont.truetype('/usr/share/fonts/dejavu-sans/DejaVuSans.ttf',16)
    def panel(group,seed,stem,arms,name):
        g=groups[group];cards=[('Reference',f'images/{g["capture"]}_{stem}_gt.png')]
        for arm in arms:
            r=next(x for x in g['rows'] if x['seed']==seed and x['arm']==arm)
            if r['status']=='complete':cards.append((arm,r['images'][stem]))
        canvas=Image.new('RGB',(400*len(cards),340),'white');draw=ImageDraw.Draw(canvas)
        for i,(label,path) in enumerate(cards):
            im=Image.open(OUT/path);im.thumbnail((396,297));canvas.paste(im,(i*400,35));draw.text((i*400+3,8),label,font=font,fill='black')
        canvas.save(OUT/'panels'/name)
    for seed in [42,43,44]:
        for stem in ['image_000055','image_000061']:
            panel('paired_shift',seed,stem,['disabled','aligned','shifted','residual'],f'paired_s{seed}_{stem}.png')
    for stem in ['image_000055','image_000061']:
        panel('feature_reconstruction_100',42,stem,['native','disabled','feature_b1e5','full_b1e6'],f'dense_{stem}.png')
    # First, middle and last validation identities from the complete t04 list.
    t04=groups['t04_replication']['views']
    for stem in [t04[0],t04[len(t04)//2],t04[-1]]:
        panel('t04_replication',42,stem,['drop_zero_repeat','attention_error_drop','shifted_attention_error_drop'],f't04_s42_{stem}.png')
    findings='''# 30 October2026: completed jobs and human review

66 of78 final30k fits have completed:33 matched-state attention forks,21 t04 replications,4 zero-feature combination controls,8 of20 feature/budget fits. Four heldout100 feature fits are running; eight reduced-budget fits remain queued. Canonical final-report job22176358 still waits for feature collector22176286. This dated snapshot does not replace the final collector. All66 scored endpoints pass final-step, PNG-hash and DreamSim-weight checks. No reserved reporting scores used.

## Matched-state attention: the large original shift gain is not robust

Whole DreamSim means: disabled.271870/repeat.275521, dropout-only.271126, error+drop.282069, aligned.288915/repeat.288538, vertical.285246, horizontal.282693, shifted.282985, residual.280962, template.292588. Shift beats aligned in only1/3 seeds (2/3 against repeated aligned), and worsens both disabled controls and dropout-only means. Original independent-start shift advantage~.0200 becomes~.00593 here. Mean absolute aligned-versus-repeat seed difference~.0203 is larger than that mean shift gap. This is a sensitivity diagnostic, not a formal uncertainty interval or evidence that all attention mechanisms are useless. Row-profile subtraction does not establish a gain over the simpler controls. SSIM can improve while DreamSim/LPIPS worsen; all metrics are retained.

## t04: no transfer advantage

Zero.406502/repeat.370207, dropout-only.401049, attention alone.426647, aligned+drop.432346, error+drop.419464, shifted+drop.419139. Neither combined arm beats the repeated zero in any seed. Shift beats aligned in2/3 seeds but remains worse than zero means. t04 is the same campus, not an independent site.

## Feature block: a lower dense mean hides a strong view tradeoff

Only completed seed42 dense/reconstruction: native.148918, disabled.159878, feature1e-6.186851, feature1e-5.131483, Full1e-6.204712, Full1e-5.228897, Full beta0.304077. Feature1e-5 lowers the mean against native, but061 improves.48907→.03788 while055 worsens.09656→.42716, and ALL other4 views worsen. Thus this is an exploratory view tradeoff, not a broadly better reconstruction or heldout gain. Full small-beta improves against its beta0 combination control but remains worse than native/disabled. Heldout100 native.267265/disabled.310038 are finished; its feature fits and the reduced-image comparisons are pending. Never merge dense target-included and heldout scores.

## Human review received and validated

One review,60/60 whole ratings,134/144 region ratings. Five references with12 building boxes; references/panel manifests/source hashes match. No region edits occurred after ratings began; last rating-history region boxes match final boxes. Prior result exposure explicitly marked seen. Missing values remain missing. Primary local summary uses32 region units rated for all4 methods (128ratings), means within each seed/view then equal weight over15 panels. Native clarity1.9944, disabled2.1611, aligned1.8722, shifted2.1056 (0–3 higher better). Whole severity native1.400, disabled1.400, aligned1.4667, shifted1.2667 (lower better). Shift versus disabled local clarity:1panel better,12ties,2worse; no attention-specific human advantage. Shift versus native:4better,10ties,1worse. These are ordinal descriptive summaries from one exposed reviewer, not significance or independent-study evidence.

Crucially, the human images are the EARLIER independent-start models, not the new paired or t04 models. Ratings cannot be transferred to different predictions. They support measuring building preservation separately from whole-image artifacts, but do not establish that aligned attention preserves buildings better than an unguided control.

Missing region entries: p001_D regions1/2; p008_A/B/C/D region1; p009_A/B/C/D region4. Full details in HUMAN_REVIEW_ANALYSIS.json. No raw submission was changed and no score was imputed. Reference-only selection order is documented, but prior exposure prevents a confirmatory importance claim.
'''
    (OUT/'FINDINGS.md').write_text(findings)
    data=dict(groups=groups,completed=results['completed'],expected=results['expected'],human_summary=human['summary'])
    page=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Paper2: 30 October results</title><style>body{font:17px/1.5 system-ui;max-width:1550px;margin:auto;padding:24px;color:#183047;background:#f4f6fa}h1,h2{line-height:1.2}p{max-width:1100px}.note{padding:16px;background:#dfeaf5;border-left:5px solid #457496}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}figure{margin:0;background:white;padding:10px}img{max-width:100%;height:auto}figure img{width:100%}select{font:inherit;padding:7px;margin:5px;max-width:100%}.scroll{overflow:auto}table{border-collapse:collapse;background:white}td,th{padding:9px;text-align:left;border-bottom:1px solid #ccd5df}a{color:#165c9b}</style>
<h1>Paper2: completed runs and your human review</h1><p class="note"><b>66/78 final fits are complete.</b> Matched-state shift tests and t04 replication do not establish an attention-specific improvement. One dense feature-loss setting lowers the mean by fixing061 while worsening the other four views. Heldout feature and reduced-image comparisons remain unfinished.</p>
<h2>Matched-state shift and t04 tests</h2><p>Every paired branch starts from the same complete step1000 state within its seed. Repeated controls reveal remaining CUDA trajectory sensitivity. The shift's mean advantage over aligned shrinks to0.00593 and wins only one of three seeds against the first aligned run. Simpler disabled/dropout-only controls have lower means. Moving the horizontal band is therefore not established as the source of a robust improvement.</p><div class="grid"><figure><img src="images/paired_shift_scores.png" alt="Paired means and seed dots"><figcaption>Paired t02: same prefix, three seeds.</figcaption></figure><figure><img src="images/t04_replication_scores.png" alt="t04 means and seed dots"><figcaption>t04: three seeds,15 validation views. Repeated zero outperforms both combinations in every seed.</figcaption></figure></div>
<h2>Your submitted review</h2><p>60 whole-image ratings and134 of144 region ratings received. The selected regions cover buildings, windows and lettering. Prior exposure was declared. Missing ratings stay blank. Local summaries compare only region cells rated for all four methods, averaging within each view and then equally over15 panels. One reviewer, ordinal scales, exploratory interpretation.</p><img src="images/human_review.png" alt="Human ratings of earlier models"><p><b>These human ratings apply to the earlier independent-start models shown on your review page.</b> They are not ratings of the new paired-state or t04 fits below. Shifted has slightly better mean building clarity than native, but disabled is highest. Shifted versus disabled: one panel better,12 ties,two worse. This supports separate evaluation of buildings and surrounding artifacts, without identifying an aligned-attention benefit.</p>
<p>Ten local entries remain blank: p001_D regions1/2; p008_A–D region1; p009_A–D region4. No region boxes were changed after ratings began. <a href="HUMAN_REVIEW_ANALYSIS.json">Complete validated human analysis</a>.</p>
<h2>Inspect every completed prediction</h2><p>Ground truth and exact scored model PNGs are linked at full resolution. Pending methods have explicit placeholders. Dense reconstruction includes evaluation images in training; heldout excludes them. All reserved reporting scores remain unused.</p><label>Study <select id="group"></select></label><label>Seed <select id="seed"></select></label><label>Validation view <select id="view"></select></label><p id="scope"></p><div class="grid" id="grid"></div>
<h2>The dense feature-loss tradeoff</h2><p>Feature weight1e-5: mean0.1315 versus native0.1489. However061 goes0.4891→0.0379 while055 goes0.0966→0.4272, and all other four views worsen. Inspect both below. This is one seed with intentionally observed targets; it does not establish missing-view improvement.</p><img src="panels/dense_image_000061.png" alt="Dense061 comparison"><img src="panels/dense_image_000055.png" alt="Dense055 comparison">
<p><a href="FINDINGS.md">Findings and limits</a> · <a href="RESULTS.json">All66 scored endpoints and12 pending cases</a> · <a href="endpoints.csv">CSV</a> · <a href="../20261029_paper2_human_review_v1/index.html">Human review page</a></p>
<script>const D=DATA,E=id=>document.getElementById(id);let labels={paired_shift:'Paired t02 —33 fits complete',t04_replication:'t04 replication —21 fits complete',feature_reconstruction_100:'Dense feature block —7 fits complete, one seed',feature_heldout_100:'Heldout100 —feature fits pending',feature_heldout_50:'Heldout50 —43 training images, comparisons pending',feature_heldout_25:'Heldout25 —22 training images, comparisons pending'};for(let k of Object.keys(D.groups))E('group').add(new Option(labels[k]||k,k));function options(e,values){let previous=e.value;e.replaceChildren(...values.map(v=>new Option(v,v)));if(values.map(String).includes(previous))e.value=previous}function card(label,src){let f=document.createElement('figure'),c=document.createElement('figcaption');c.textContent=label;f.append(c);if(src){let a=document.createElement('a'),im=document.createElement('img');a.href=src;im.src=src;im.alt=label;a.append(im);f.append(a)}return f}function show(){let group=D.groups[E('group').value],seed=+E('seed').value,view=E('view').value;E('grid').replaceChildren(card('Reference','images/'+group.capture+'_'+view+'_gt.png'));for(let row of group.rows.filter(r=>r.seed===seed)){let score=row.scores[view];E('grid').append(card(row.arm+(score?' • DreamSim '+score.dreamsim.toFixed(5):' • pending'),row.images[view]))}E('scope').textContent=E('group').value.includes('reconstruction')?'Observed-target recreation. These evaluation photographs were included in training.':'Heldout validation. Evaluation RGB excluded from reconstruction fitting.'}function selectGroup(){let g=D.groups[E('group').value];options(E('seed'),g.seeds);options(E('view'),g.views);show()}E('group').onchange=selectGroup;E('seed').onchange=show;E('view').onchange=show;selectGroup();</script></html>'''
    (OUT/'index.html').write_text(page.replace('DATA',json.dumps(data)))
    write(OUT/'VIEWER_DATA.json',data)
    write(OUT/'ARTIFACT_AUDIT.json',dict(complete_endpoints=66,expected=78,scored_predictions=540,models_modified=False,
        reporting_test_scored=False,human_source_sha256=human['source_sha256'],source_script_sha256=sha(__file__),
        output_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='ARTIFACT_AUDIT.json'}))
    print(json.dumps(dict(report=str(OUT/'index.html'),completed=66,expected=78,human_whole=60,human_local=134)))


if __name__=='__main__':build()
