#!/usr/bin/env python3
"""Build a blinded, pilot-only human review package from audited composites.

No GPU work. Writes imagery only to --output (outside the repository by default).
Never imports historical machine labels or modifies experiment artifacts.
"""
import argparse
import csv
import hashlib
import io
import json
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/human_review_pilot')
TAGS = ['blur', 'floaters', 'opacity', 'dynamic', 'specular', 'missingobject']
STEMS = ['image_000091', 'image_000095', 'image_000100']
FONT_PATH = '/usr/share/fonts/dejavu/DejaVuSans.ttf'


@lru_cache(maxsize=None)
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def font(size):
    return ImageFont.truetype(FONT_PATH, size)


def draw_panel(path, title, reference, predictions, notice=None, footer=None):
    """Native-resolution images on a padded grid; no image resampling."""
    width = max([reference.width] + [im.width for _, im in predictions])
    height = max([reference.height] + [im.height for _, im in predictions])
    pad, header, label = 18, 112, 52
    canvas = Image.new('RGB', (4 * (width + pad) + pad,
                              header + 2 * (height + label + pad) + pad), '#e5e7eb')
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), title, fill='#111827', font=font(30))
    draw.text((pad, 56), notice or 'PILOT: unmatched settings and reference pixel grids. Native pixels; no resampling.',
              fill='#7c2d12', font=font(23))
    cells = [('Reference (common display)', reference)] + predictions
    for idx, (name, im) in enumerate(cells):
        x = pad + (idx % 4) * (width + pad)
        y = header + (idx // 4) * (height + label + pad)
        draw.rectangle((x, y, x + width, y + height + label), fill='white')
        draw.text((x + 12, y + 9), name, fill='#111827', font=font(27))
        canvas.paste(im, (x, y + label))
    x = pad + 3 * (width + pad)
    y = header + height + label + pad
    for j, line in enumerate(footer or ['Rate A-F in the review page.', 'Use each native pair to inspect',
                              'its exact reference image.', 'Labels shuffle independently',
                              'for every panel.', '', 'No prior AI labels are supplied.',
                              'Do not transfer these ratings', 'to corrected experiments.']):
        draw.text((x + 18, y + 30 + 42 * j), line, fill='#111827', font=font(27))
    canvas.save(path)


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    for subdir in ['panels', 'pairs', 'keys']:
        (output / subdir).mkdir(exist_ok=True)
    audit_path = HERE / 'evidence_audit.json'
    evidence = json.loads(audit_path.read_text())
    runs = [r for r in evidence['runs'] if r['scene'] == 't02' and r['budget'] == 100]
    assert len(runs) == 12
    panels, keys, provenance, ratings = [], [], [], []
    for protocol in ['holdout', 'reconstruction']:
        selected = sorted([r for r in runs if r['protocol'] == protocol], key=lambda r: r['row'])
        assert len(selected) == 6
        for stem in STEMS:
            panel_id = f't02_{protocol}_100_{stem}'
            rng = random.Random(int(hashlib.sha256(panel_id.encode()).hexdigest()[:16], 16))
            shuffled = selected.copy()
            rng.shuffle(shuffled)
            predictions, sources = [], []
            for code, run in zip('ABCDEF', shuffled):
                metric_path = Path(run['source'])
                assert sha(metric_path) == run['source_sha256'], metric_path
                metric = json.loads(metric_path.read_text())
                assert metric['checkpoint'] == run['checkpoint']
                rows = [r for r in metric['per_image'] if r['image_stem'] == stem]
                assert len(rows) == 1
                row = rows[0]
                composite = Path(metric['dreamsim_source']['composite_dir']) / f"eval_img_{row['frame_index']:04d}.png"
                with Image.open(composite) as source:
                    source = source.convert('RGB')
                    assert source.width % 2 == 0
                    ref = source.crop((0, 0, source.width // 2, source.height))
                    pred = source.crop((source.width // 2, 0, source.width, source.height))
                    pair_path = output / 'pairs' / f'{panel_id}_{code}.png'
                    # Preserve the original exact composite bytes under a blinded filename.
                    pair_path.write_bytes(composite.read_bytes())
                if run['method'] == 'WRIVA + NeRF':
                    common_reference = ref.copy()
                predictions.append((code, pred))
                checkpoint = Path(run['checkpoint'])
                key = dict(panel_id=panel_id, code=code, method=run['method'])
                keys.append(key)
                sources.append(dict(
                    **key, image_stem=stem, protocol=protocol, budget=100,
                    metric_path=str(metric_path), metric_sha256=sha(metric_path),
                    checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                    config_path=run['config'], config_sha256=sha(run['config']),
                    frame_index=row['frame_index'], composite_path=str(composite),
                    composite_sha256=sha(composite), reference_size=list(ref.size),
                    prediction_size=list(pred.size), reference_pixel_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                    prediction_pixel_sha256=hashlib.sha256(pred.tobytes()).hexdigest(),
                    blinded_pair=str(pair_path.relative_to(output)), pair_sha256=sha(pair_path),
                    metrics={k: row[k] for k in ['psnr', 'ssim', 'lpips', 'dreamsim']},
                    metric_implementation=metric['dreamsim_source']))
                ratings.append(dict(panel_id=panel_id, code=code, reviewer='', reviewed=False,
                                    severity=None, **{tag: None for tag in TAGS}, comments=''))
            track = 'renderer-held-out' if protocol == 'holdout' else 'recreation (targets trained)'
            title = f't02 / {stem} / {track} / 100% historical support'
            panel_path = output / 'panels' / f'{panel_id}.png'
            draw_panel(panel_path, title, common_reference, predictions)
            panels.append(dict(panel_id=panel_id, title=title,
                               panel=str(panel_path.relative_to(output)), codes=list('ABCDEF')))
            provenance.append(dict(panel_id=panel_id, panel_sha256=sha(panel_path), sources=sources))
    meta = dict(package='paper1_human_review_pilot_v1', evidence_status='historical_unharmonized_pilot',
                generated_by='build_human_review.py', audit_path=str(audit_path), audit_sha256=sha(audit_path),
                selection='Prespecified first/middle/last named targets 091,095,100; no metric ranking.',
                restriction='Local-only image package; dataset redistribution terms still apply.',
                limitations=['Pipeline settings differ; these are not corrected controlled-run results.',
                             'Reference pixel grids differ; common reference is WRIVA Nerfacto. Each exact source pair is available.',
                             'Targets participate in calibration; reconstruction targets also participate in renderer fitting.',
                             'Historical protocols may differ beyond renderer target inclusion; do not interpret their difference causally.',
                             'A-F mappings shuffle per panel. Preserve keys before unblinding.',
                             'Do not attach these ratings to future v2 target IDs or checkpoints.'])
    (output / 'keys' / 'blind_key.json').write_text(json.dumps(dict(meta=meta, keys=keys), indent=2) + '\n')
    (output / 'keys' / 'provenance_manifest.json').write_text(json.dumps(dict(meta=meta, panels=provenance), indent=2) + '\n')
    (output / 'ratings_template.json').write_text(json.dumps(dict(meta=meta, ratings=ratings), indent=2) + '\n')
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(ratings[0]))
    writer.writeheader()
    writer.writerows(ratings)
    (output / 'ratings_template.csv').write_text(buf.getvalue())
    script = SCRIPT.replace('__PANELS__', json.dumps(panels)).replace('__TAGS__', json.dumps(TAGS))
    (output / 'index.html').write_text(HTML.replace('__SCRIPT__', script))
    (output / 'README.md').write_text(
        '# Pilot human review\n\nOpen index.html locally. Rate each A–F prediction using its native pair (reference left, prediction right). '
        'Export JSON or CSV before closing the page; browser autosave is best-effort and browser-specific. '
        'Nothing is uploaded. No automatic labels are prefilled.\n\n'
        'These six panels are historical pilots, not corrected experiments. Source settings and reference grids differ. '
        'The common panel reference is WRIVA Nerfacto; the exact reference for every prediction is in its native pair. '
        'Full-resolution contact sheets preserve native image pixels by padding. '
        'Targets 091/095/100 are a prespecified diagnostic sample, not a prevalence sample. '
        'Ratings must not be transferred to new targets or checkpoints.\n\n'
        'For a second rater, use a separate browser/profile or export the first ratings and reset. '
        'Unblinding and exact hashes/checkpoints are in keys/, intentionally not linked from the rating page. '
        'Do not inspect those files before rating if blinding is desired. '
        'The key is separate, not access-controlled. Images remain outside git.\n')
    print(json.dumps(dict(output=str(output), index=str(output / 'index.html'),
                          panels=len(panels), predictions=len(ratings)), indent=2))


HTML = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Paper 1: pilot human verification</title><style>
body{font:16px/1.5 system-ui;margin:24px auto;max-width:1500px;padding:0 20px;color:#172033;background:#f8fafc}
h1{font-size:28px} .warning{background:#fff4df;border-left:5px solid #b45309;padding:14px}
.toolbar{position:sticky;top:0;background:#fff;padding:12px;box-shadow:0 2px 8px #bbb;z-index:2;display:flex;gap:10px;flex-wrap:wrap}
button,input,select,textarea{font:inherit}button{padding:8px 13px;cursor:pointer}section{margin:32px 0;padding:20px;background:white;border:1px solid #d8dee8}
.panel{width:100%;height:auto;border:1px solid #ccc}table{width:100%;border-collapse:collapse}th,td{padding:9px;text-align:left;border-bottom:1px solid #ddd}
textarea{width:95%;min-width:130px} .scroll{overflow:auto}a{color:#164eab}small{color:#455}
</style><h1>Paper 1: pilot human verification</h1>
<p class="warning"><strong>Historical pilot only.</strong> Settings and reference pixel grids differ across pipelines. These ratings will not be attached to corrected runs.
The panel uses one common reference for orientation; each native pair contains the exact reference (left) and prediction (right) used by that pipeline.
Labels A–F are shuffled independently for every panel. Do not compare a letter across panels.</p>
<p>Inspect the full image and native pairs, then rate each prediction. No AI labels are supplied. Ratings describe visible symptoms, not inferred causes.
This first/middle/last target sample is for diagnosis; it does not estimate dataset-wide failure prevalence.</p>
<p><strong>Rubric:</strong> blur = diffuse loss of detail; floaters = shards/streaks or intruding structure; opacity = haze/obscuration;
dynamic = mismatch involving a transient object; specular = reflection/glass mismatch; missingobject = reference content absent in prediction.
<strong>Overall severity:</strong> 0 no visible failure, 1 localized/minor, 2 conspicuous but scene usable, 3 dominant/severely corrupted. Leave unrated until inspected.</p>
<div class="toolbar"><label>Reviewer <input id="reviewer" placeholder="Name or anonymous ID"></label><button id="json">Export JSON</button><button id="csv">Export CSV</button><button id="reset">Reset this browser</button><span id="status"></span></div>
<p><small>Autosave stays in this browser only, when supported. Export before closing. No data is uploaded.
For a second rater use a separate browser/profile. Empty templates: <a href="ratings_template.json">JSON</a> / <a href="ratings_template.csv">CSV</a>.</small></p>
<main id="panels"></main><script>__SCRIPT__</script></html>'''

SCRIPT = r'''
const panels=__PANELS__, tags=__TAGS__, storageKey='paper1-human-review-pilot-v1';
const records=panels.flatMap(p=>p.codes.map(code=>({panel_id:p.panel_id,code,reviewer:'',reviewed:false,severity:null,...Object.fromEntries(tags.map(t=>[t,null])),comments:''})));
let autosave=true;try{const old=JSON.parse(localStorage.getItem(storageKey)||'null');if(old){for(const row of records){const saved=old.ratings.find(x=>x.panel_id===row.panel_id&&x.code===row.code);if(saved)Object.assign(row,saved)}document.querySelector('#reviewer').value=old.reviewer||''}}catch(e){autosave=false}
const find=(p,c)=>records.find(r=>r.panel_id===p&&r.code===c);
function status(){document.querySelector('#status').textContent=records.filter(x=>x.reviewed).length+'/36 reviewed'+(autosave?' · autosave active':' · export to save')}
function save(){for(const r of records)r.reviewer=document.querySelector('#reviewer').value;try{localStorage.setItem(storageKey,JSON.stringify({reviewer:document.querySelector('#reviewer').value,ratings:records}))}catch(e){autosave=false}status()}
const main=document.querySelector('#panels');
for(const p of panels){const section=document.createElement('section');const heading=document.createElement('h2');heading.textContent=p.title;section.append(heading);
 const link=document.createElement('a');link.href=p.panel;link.target='_blank';link.textContent='Open full-resolution contact sheet';section.append(link);
 const img=document.createElement('img');img.className='panel';img.src=p.panel;img.alt=p.title+' — reference and six blinded predictions';section.append(img);
 const scroll=document.createElement('div');scroll.className='scroll';const table=document.createElement('table');table.innerHTML='<thead><tr><th>Prediction / native pair</th><th>Reviewed</th>'+tags.map(t=>'<th>'+t+'</th>').join('')+'<th>Severity</th><th>Comments</th></tr></thead>';const body=document.createElement('tbody');
 for(const code of p.codes){const row=find(p.panel_id,code),tr=document.createElement('tr');const name=document.createElement('td');const pair=document.createElement('a');pair.href='pairs/'+p.panel_id+'_'+code+'.png';pair.target='_blank';pair.textContent=code+' — native pair';name.append(pair);tr.append(name);
  for(const field of ['reviewed',...tags]){const td=document.createElement('td'),input=document.createElement('input');input.type='checkbox';input.checked=row[field]===true;input.setAttribute('aria-label',code+' '+field);input.onchange=()=>{row[field]=input.checked;if(field==='reviewed'&&input.checked){for(const tag of tags)if(row[tag]===null)row[tag]=false}save()};td.append(input);tr.append(td)}
  const td=document.createElement('td'),select=document.createElement('select');select.innerHTML='<option value="">Unrated</option>'+[0,1,2,3].map(n=>'<option value="'+n+'">'+n+'</option>').join('');select.value=row.severity===null?'':String(row.severity);select.setAttribute('aria-label',code+' severity');select.onchange=()=>{row.severity=select.value===''?null:Number(select.value);save()};td.append(select);tr.append(td);
  const comments=document.createElement('td'),textarea=document.createElement('textarea');textarea.value=row.comments;textarea.setAttribute('aria-label',code+' comments');textarea.oninput=()=>{row.comments=textarea.value;save()};comments.append(textarea);tr.append(comments);body.append(tr)}
 table.append(body);scroll.append(table);section.append(scroll);main.append(section)}
document.querySelector('#reviewer').oninput=save;
function download(content,type,extension){const blob=new Blob([content],{type}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='paper1_pilot_ratings_'+(document.querySelector('#reviewer').value||'anonymous').replace(/[^a-zA-Z0-9_-]/g,'_')+'.'+extension;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
document.querySelector('#json').onclick=()=>{save();download(JSON.stringify({package:'paper1_human_review_pilot_v1',evidence_status:'historical_unharmonized_pilot',exported_utc:new Date().toISOString(),ratings:records},null,2),'application/json','json')};
document.querySelector('#csv').onclick=()=>{save();const fields=Object.keys(records[0]),quote=x=>x===null?'':'"'+String(x).replace(/"/g,'""')+'"';download([fields.join(','),...records.map(r=>fields.map(f=>quote(r[f])).join(','))].join('\r\n'),'text/csv','csv')};
document.querySelector('#reset').onclick=()=>{if(confirm('Clear this browser’s pilot ratings? Export first to preserve your work.')){try{localStorage.removeItem(storageKey)}catch(e){}location.reload()}};status();
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() == HERE.parents[1] or HERE.parents[1] in args.output.resolve().parents:
        parser.error('Image output must remain outside the repository.')
    build(args.output)
