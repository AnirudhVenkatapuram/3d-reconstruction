"""Build an offline validation-only reference/anonymous-prediction review."""
from pathlib import Path
import hashlib,json,random,shutil

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf')
BASE=ROOT/'local_artifacts/fsgr_research'
OUT=BASE/'20261029_paper2_human_review_v1'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build():
    if OUT.exists():raise RuntimeError('Preserve human-review artifacts and browser key')
    OUT.mkdir();(OUT/'images').mkdir();(OUT/'responses').mkdir()
    a=read(BASE/'20261029_attention_complete_review_v1/RESULTS.json')['rows']
    b=read(BASE/'20261029_dropout_completed_review_v1/RESULTS.json')['rows']
    selected=[]
    for seed in [42,43,44]:
        selected += [next(r for r in a if r['capture']=='t02' and r['task']['seed']==seed and r['task']['arm']==arm) for arm in ['native','disabled']]
        selected += [next(r for r in b if r['task']['seed']==seed and r['task']['arm']==arm) for arm in ['attention_error_drop','shifted_attention_error_drop']]
    stems=['image_000020','image_000050','image_000055','image_000061','image_000076']
    refs=[];panels=[];key=[]
    for stem in stems:
        r=selected[0];path=Path(r['task']['case'])/r['task']['arm']/'validation/pairs'/f'gt_{stem}.png'
        expected=next(x for x in r['per_image'] if x['image_stem']==stem)['ground_truth_sha256']
        assert sha(path)==expected
        dest=OUT/'images'/f'ref_{stem}.png';shutil.copyfile(path,dest)
        refs.append(dict(stem=stem,image='images/'+dest.name,sha256=sha(dest)))
        for seed in [42,43,44]:
            rows=[r for r in selected if r['task']['seed']==seed]
            random.Random('human-review-20261029-'+stem+'-'+str(seed)).shuffle(rows)
            panel_id=f'p{len(panels)+1:03}';cards=[]
            for label,row in zip('ABCD',rows):
                source=Path(row['task']['case'])/row['task']['arm']/'validation/pairs'/f'pred_{stem}.png'
                expected=next(x for x in row['per_image'] if x['image_stem']==stem)['prediction_sha256'];assert sha(source)==expected
                dest=OUT/'images'/f'{panel_id}_{label}.png';shutil.copyfile(source,dest)
                cards.append(dict(label=label,image='images/'+dest.name,sha256=sha(dest)))
                key.append(dict(panel_id=panel_id,label=label,stem=stem,seed=seed,arm=row['task']['arm'],original=str(source),sha256=expected))
            panels.append(dict(id=panel_id,stem=stem,cards=cards))
    manifest=dict(schema='fsgr_human_review_v1',references=refs,panels=panels,
        ratings_prefilled=False,human_verified=False,validation_only=True,reporting_test_scored=False,
        annotation_scope='Exploratory human region proposals and ratings; reviewers may already have seen earlier outputs. Method/seed/metric labels hidden on this page.',
        source_kind='Exact saved RGB PNGs; no hybrids or attention overlays')
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (OUT/'private_key.json').write_text(json.dumps(key,indent=2)+'\n')
    page=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Paper2 human review</title>
<style>body{font:17px/1.5 system-ui;color:#19324a;background:#f4f6fa;max-width:1500px;margin:auto;padding:22px}h1,h2{line-height:1.2}button,select,input,textarea{font:inherit;max-width:100%;padding:6px;margin:4px}button{cursor:pointer}textarea{width:95%;min-height:50px}.box{padding:14px;background:white;margin:14px 0;border-radius:8px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:12px}img,canvas{max-width:100%;height:auto}canvas{touch-action:none;cursor:crosshair;width:100%}figure{margin:0}label{display:block}#status{background:#deebf8;padding:12px}.small{font-size:14px}.warn{color:#914500}</style>
<h1>Paper2: your visual review</h1><p>First mark important regions in the five reference photographs. Then rate anonymous predictions against those references. There are15 panels, four predictions each, from three training seeds. Methods and scores are hidden; the pictures are original model renders.</p>
<p class="warn">This is exploratory review: you have already seen some results. Please record that exposure below. Ratings are not a confirmatory or independent human study by themselves.</p>
<div class="box"><label>Reviewer identifier <input id="reviewer" placeholder="Your initials or identifier"></label><label>Prior exposure <select id="exposure"><option value="">Choose…</option><option value="seen">I have seen earlier predictions or method results</option><option value="none">I have not seen predictions or method results</option></select></label></div>
<button id="referencesTab">1. Important reference regions</button><button id="predictionsTab">2. Rate anonymous predictions</button><button id="export">Export review JSON</button><p id="status" role="status"></p>
<section id="references"><h2>1. Define what matters before rating</h2><p>Choose a reference and drag a rectangle around a part you consider important. Add a short reason, such as “entrance geometry”, “readable lettering” or “window boundaries”. You can mark several regions. Select details because they matter to you, not because a prediction handles them well. Avoid changing regions after rating predictions; exported review records whether ratings already existed.</p><label>Reference image <select id="reference"></select></label><div class="box"><canvas id="canvas" width="1008" height="756"></canvas></div><div id="regions"></div><button id="clearRegions">Clear regions for this reference</button></section>
<section id="predictions" hidden><h2>2. Compare each prediction with the reference</h2><p><b>Whole-image severity:</b>0 no clear failure;1 mild;2 major;3 severe. Consider missing content, floaters, streaks, veils and structural distortion. <b>Region clarity:</b>0 absent/hidden;1 poor;2 partly preserved;3 clear and faithful to the reference. Sharp-looking artifacts should not receive a high clarity rating.</p><label>Panel <select id="panel"></select></label><figure class="box"><figcaption id="referenceCaption"></figcaption><img id="predictionReference" alt="Ground-truth reference"></figure><div class="grid" id="cards"></div></section>
<p class="small">Entries are saved in this browser only. Export JSON, then put the downloaded file in this folder's <b>responses/</b> directory (or share its path). Browser storage does not write research files. No ratings have been prefilled by AI. The five images are validation references; reserved test predictions are not included.</p>
<script>const M=DATA, K='fsgr-paper2-human-review-v1-20261029';let S;try{S=JSON.parse(localStorage.getItem(K))}catch(e){}S=S||{reviewer:'',exposure:'',regions:{},ratings:{},regionEdits:[],openedPredictions:false};const E=id=>document.getElementById(id);let loaded=null,start=null;
function save(){S.reviewer=E('reviewer').value;S.exposure=E('exposure').value;try{localStorage.setItem(K,JSON.stringify(S));E('status').textContent='Saved in this browser. '+Object.values(S.regions).reduce((n,r)=>n+r.length,0)+' regions; '+Object.values(S.ratings).filter(r=>r.severity!=='').length+' of60 whole-image ratings. Export JSON to preserve/share.'}catch(e){E('status').textContent='Browser storage unavailable. Export JSON to preserve your entries.'}}
E('reviewer').value=S.reviewer;E('exposure').value=S.exposure;E('reviewer').oninput=save;E('exposure').onchange=save;
for(let r of M.references)E('reference').add(new Option(r.stem,r.stem));for(let p of M.panels)E('panel').add(new Option(p.id+' · '+p.stem,p.id));
function boxes(){return S.regions[E('reference').value]||[]}function redraw(){let c=E('canvas'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);if(loaded)x.drawImage(loaded,0,0);x.lineWidth=3;x.font='22px system-ui';boxes().forEach((b,i)=>{x.strokeStyle='#fd4';x.fillStyle='#112';let [l,t,r,d]=b.box;x.strokeRect(l,t,r-l,d-t);x.fillRect(l,t,35,28);x.fillStyle='#fff';x.fillText(String(i+1),l+7,t+22)})}
function regionEdit(){S.regionEdits.push({time:new Date().toISOString(),stem:E('reference').value,ratingsAlreadyStarted:Object.keys(S.ratings).length>0});save()}
function showRegions(){let root=E('regions');root.replaceChildren();boxes().forEach((b,i)=>{let d=document.createElement('div');d.className='box';let label=document.createElement('label');label.textContent='Region '+(i+1)+' '+JSON.stringify(b.box)+' — why is it important?';let t=document.createElement('textarea');t.value=b.reason;t.oninput=()=>{b.reason=t.value;regionEdit()};let button=document.createElement('button');button.textContent='Remove region '+(i+1);button.onclick=()=>{boxes().splice(i,1);regionEdit();redraw();showRegions()};d.append(label,t,button);root.append(d)})}
async function showReference(){let r=M.references.find(r=>r.stem===E('reference').value);loaded=new Image();loaded.src=r.image;await loaded.decode();E('canvas').width=loaded.naturalWidth;E('canvas').height=loaded.naturalHeight;redraw();showRegions()}
function point(e){let c=E('canvas'),r=c.getBoundingClientRect();return [Math.round((e.clientX-r.left)*c.width/r.width),Math.round((e.clientY-r.top)*c.height/r.height)]}
E('canvas').onpointerdown=e=>{start=point(e);E('canvas').setPointerCapture(e.pointerId)};
E('canvas').onpointermove=e=>{if(!start)return;redraw();let p=point(e),x=E('canvas').getContext('2d');x.strokeStyle='#f43';x.strokeRect(start[0],start[1],p[0]-start[0],p[1]-start[1])};
E('canvas').onpointerup=e=>{if(!start)return;let q=point(e),c=E('canvas'),b=[Math.max(0,Math.min(start[0],q[0])),Math.max(0,Math.min(start[1],q[1])),Math.min(c.width,Math.max(start[0],q[0])),Math.min(c.height,Math.max(start[1],q[1]))];start=null;if(b[2]-b[0]>=5&&b[3]-b[1]>=5){let stem=E('reference').value;(S.regions[stem]||(S.regions[stem]=[])).push({box:b,reason:''});regionEdit()}redraw();showRegions()};E('canvas').onpointercancel=()=>{start=null;redraw()};E('reference').onchange=showReference;
E('clearRegions').onclick=()=>{S.regions[E('reference').value]=[];regionEdit();redraw();showRegions()};
function choice(value,labels,change){let s=document.createElement('select');s.add(new Option('Choose…',''));labels.forEach((l,i)=>s.add(new Option(i+' — '+l,String(i))));s.value=value;s.onchange=()=>change(s.value);return s}
function rating(key){return S.ratings[key]||{severity:'',clarity:{},notes:''}}
function writeRating(key,r){S.ratings[key]=r;let p=M.panels.find(p=>p.id===key.split('_')[0]);(S.ratingHistory||(S.ratingHistory=[])).push({time:new Date().toISOString(),key,rating:JSON.parse(JSON.stringify(r)),regions:JSON.parse(JSON.stringify(S.regions[p.stem]||[]))});save()}
let panelVersion=0;async function showPanel(){let version=++panelVersion,p=M.panels.find(p=>p.id===E('panel').value),ref=M.references.find(r=>r.stem===p.stem),regions=S.regions[p.stem]||[];E('predictionReference').src=ref.image;E('referenceCaption').textContent='Reference '+p.stem+' — '+regions.length+' selected important regions';E('cards').replaceChildren();
for(let card of p.cards){let key=p.id+'_'+card.label,r=rating(key),d=document.createElement('div');d.className='box';let h=document.createElement('h3');h.textContent='Prediction '+card.label;let im=document.createElement('img');im.src=card.image;im.alt='Prediction '+card.label;let whole=document.createElement('label');whole.textContent='Whole-image failure severity ';whole.append(choice(r.severity,['no clear failure','mild','major','severe'],v=>{r.severity=v;writeRating(key,r)}));d.append(h,im,whole);
if(!regions.length){let t=document.createElement('p');t.textContent='No important regions selected. Whole-image rating is available.';d.append(t)}else{await im.decode();if(version!==panelVersion)return;for(let [i,b]of regions.entries()){let c=document.createElement('canvas');c.width=b.box[2]-b.box[0];c.height=b.box[3]-b.box[1];c.getContext('2d').drawImage(im,b.box[0],b.box[1],c.width,c.height,0,0,c.width,c.height);let l=document.createElement('label');l.textContent='Region '+(i+1)+' clarity: '+b.reason+' ';l.append(choice(r.clarity[String(i)]??'',['absent or hidden','poor','partly preserved','clear and faithful'],v=>{r.clarity[String(i)]=v;writeRating(key,r)}));d.append(c,l)}}let label=document.createElement('label');label.textContent='Visible issues or comments';let notes=document.createElement('textarea');notes.value=r.notes;notes.oninput=()=>{r.notes=notes.value;writeRating(key,r)};d.append(label,notes);E('cards').append(d)}}
E('panel').onchange=showPanel;E('referencesTab').onclick=()=>{E('references').hidden=false;E('predictions').hidden=true};E('predictionsTab').onclick=()=>{S.openedPredictions=true;save();E('references').hidden=true;E('predictions').hidden=false;showPanel()};
E('export').onclick=()=>{save();let output={schema:M.schema,exported_utc:new Date().toISOString(),reviewer:S.reviewer,prior_exposure:S.exposure,annotation_status:'exploratory_human_entries_pending_research_validation',references:M.references,panels:M.panels,regions:S.regions,ratings:S.ratings,regionEditHistory:S.regionEdits,ratingHistory:S.ratingHistory||[],openedPredictions:S.openedPredictions,reporting_test_scored:false,ratings_prefilled:false};let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(output,null,2)],{type:'application/json'}));a.download='paper2_human_review_'+(S.reviewer.replace(/[^a-zA-Z0-9_-]/g,'')||'anonymous')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};showReference();save();</script></html>'''
    (OUT/'index.html').write_text(page.replace('DATA',json.dumps(manifest)))
    (OUT/'README.md').write_text('Open index.html. First mark important regions on the five validation references; then rate anonymous predictions. Export JSON and save it under responses/. Browser storage alone does not update these files. All60 prediction slots are initially unrated. Prior exposure is recorded; these ratings are exploratory. Do not use private_key.json until ratings are exported.\n')
    (OUT/'responses/README.txt').write_text('Put exported paper2_human_review_*.json files here. No human responses are present initially.\n')
    (OUT/'SOURCE_AUDIT.json').write_text(json.dumps(dict(exact_copied_predictions=60,exact_copied_references=5,all_hashes_checked=True,
        manifest_sha256=sha(OUT/'MANIFEST.json'),page_sha256=sha(OUT/'index.html'),key_sha256=sha(OUT/'private_key.json'),reporting_test_scored=False),indent=2)+'\n')
    print(OUT/'index.html')


if __name__=='__main__':build()
