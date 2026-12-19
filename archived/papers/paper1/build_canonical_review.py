#!/usr/bin/env python3
"""Build blinded human review panels from real completed canonical v2 cells.

Pending/runtime-failed groups are reported as waiting, never pictured as results.
Documented missing calibration targets are explicit unavailable cells, not ratings.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import random
import re
import traceback
from pathlib import Path

from PIL import Image, ImageDraw
from build_human_review import TAGS, HTML, SCRIPT, draw_panel, font, sha

HERE = Path(__file__).resolve().parent
ARTIFACTS = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication')


def placeholder(size):
    image = Image.new('RGB', size, '#f3f4f6')
    draw = ImageDraw.Draw(image)
    for y, line in enumerate(['Unavailable target', 'No quality score or', 'human artifact rating assigned.']):
        draw.text((35, 80 + 60*y), line, fill='#7f1d1d', font=font(31))
    return image


def review_html(panels, summary_hash):
    info = "package:'paper1_human_review_canonical_v2',evidence_status:'canonical_v2',summary_sha256:'" + summary_hash + "'"
    script = SCRIPT.replace('__PANELS__', json.dumps(panels)).replace('__TAGS__', json.dumps(TAGS))
    script = script.replace('paper1-human-review-pilot-v1', 'paper1-human-review-canonical-v2-'+summary_hash[:16])
    script = script.replace("'/36 reviewed'", "'/"+str(6*len(panels))+" reviewed'")
    script = script.replace("package:'paper1_human_review_pilot_v1',evidence_status:'historical_unharmonized_pilot'", info)
    script = script.replace('paper1_pilot_ratings_', 'paper1_v2_ratings_').replace('pilot ratings?', 'canonical ratings?')
    script = script.replace("panel_id:p.panel_id,code,reviewer:", "panel_id:p.panel_id,code,available:!(p.unavailable_codes||[]).includes(code),reviewer:")
    script = script.replace("input.type='checkbox';input.checked", "input.type='checkbox';input.disabled=!row.available;input.checked")
    script = script.replace('select.value=row.severity', 'select.disabled=!row.available;select.value=row.severity')
    script = script.replace('textarea.value=row.comments', 'textarea.disabled=!row.available;textarea.value=row.comments')
    script = script.replace("pair.textContent=code+' — native pair';", "pair.textContent=code+' — native pair';if(!row.available){pair.removeAttribute('href');pair.textContent=code+' — unavailable'}")
    page = HTML.replace('pilot human verification', 'canonical human verification')
    warning = ('<p class="warning"><strong>Canonical v2 evidence.</strong> Panels use actual completed checkpoints and exact scored image pairs. '
               'A–F labels shuffle independently per panel. Unregistered/unavailable targets are displayed explicitly and have no quality or artifact rating. '
               'No AI labels are supplied. This diagnostic sample does not estimate dataset-wide prevalence.</p>')
    page = re.sub(r'<p class="warning">.*?</p>', lambda _: warning, page, flags=re.S)
    if not panels:
        page=page.replace('<main id="panels">','<p><strong>No completed six-method panels are ready yet.</strong> Pending groups are listed in review_status.json. No placeholder results or labels were generated.</p><main id="panels">')
        script+="\n document.querySelector('#json').disabled=true;document.querySelector('#csv').disabled=true;\n"
    return page.replace('__SCRIPT__', script)


def build(manifest_path, summary_path, output, budgets, seeds, target_selection='first_middle_last'):
    if output.resolve() == HERE.parents[1] or HERE.parents[1] in output.resolve().parents:
        raise ValueError('Image package must remain outside the repository')
    for folder in ['panels', 'pairs', 'keys']:
        (output/folder).mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    with summary_path.open() as stream:
        summary = {r['cell_id']: r for r in csv.DictReader(stream)}
    group_fields = ['scene', 'track', 'budget', 'seed']
    groups = {}
    for cell in manifest['cells']:
        if cell['budget'] in budgets and cell['seed'] in seeds:
            groups.setdefault(tuple(cell[f] for f in group_fields), []).append(cell)
    panels, ratings, keys, provenance, waiting = [], [], [], [], []
    checkpoint_hashes = {}
    summary_hash = sha(summary_path)
    for group, cells in sorted(groups.items()):
        if len(cells) != 6:
            raise ValueError(f'Expected six method cells: {group}')
        if any(summary.get(c['cell_id'], {}).get('status') not in ['complete', 'calibration_failed'] for c in cells):
            waiting.append(dict(group=dict(zip(group_fields, group)), reason='All six method cells have not reached complete or documented calibration-failed status'))
            continue
        targets = {tuple(c['scoring_filenames']) for c in cells}
        if len(targets) != 1:
            raise ValueError(f'Method target identities differ: {group}')
        targets = sorted(next(iter(targets)))
        selected_targets = targets if target_selection == 'all_designated' else [targets[i] for i in sorted({0, len(targets)//2, len(targets)-1})]
        loaded = {}
        for cell in cells:
            row = summary[cell['cell_id']]
            if row['status'] == 'calibration_failed':
                failure = Path(cell['output'])/'cell_failed.json'
                if not failure.exists() or json.loads(failure.read_text()).get('status') != 'calibration_failed':
                    raise ValueError(f'Undocumented calibration failure: {cell["cell_id"]}')
                loaded[cell['cell_id']] = dict(row=row, metrics=None, failure=str(failure), failure_sha256=sha(failure))
            else:
                metric_path = Path(row['metric_path'])
                if sha(metric_path) != row['metric_sha256']:
                    raise ValueError(f'Metric hash changed: {metric_path}')
                metrics = json.loads(metric_path.read_text())
                if metrics.get('schema_version') != 2:
                    raise ValueError('Historical metrics cannot enter a canonical review package')
                loaded[cell['cell_id']] = dict(row=row, metrics=metrics)
        for target in selected_targets:
            stem = Path(target).stem
            panel_id = '_'.join(map(str,group))+'_'+stem
            shuffled = sorted(cells,key=lambda c:(c['pose_source'],c['renderer']))
            random.Random(int(hashlib.sha256(panel_id.encode()).hexdigest()[:16],16)).shuffle(shuffled)
            predictions, unavailable, sources, reference, pixel_hash = [], [], [], None, None
            for code, cell in zip('ABCDEF',shuffled):
                result = loaded[cell['cell_id']]
                raw = result['metrics']
                match = [r for r in raw['per_image'] if r['image_stem']==stem] if raw else []
                if len(match)>1:
                    raise ValueError('Duplicate target row')
                key = dict(panel_id=panel_id,code=code,cell_id=cell['cell_id'],pose_source=cell['pose_source'],renderer=cell['renderer'])
                keys.append(key)
                available = bool(match)
                record = dict(**key,available=available,metric_path=result['row']['metric_path'],metric_sha256=result['row']['metric_sha256'])
                if available:
                    row = match[0]
                    pair_dir = Path(result['row']['metric_path']).parent/'pairs'
                    gt_path, pred_path = pair_dir/f'gt_{stem}.png', pair_dir/f'pred_{stem}.png'
                    if sha(gt_path)!=row['ground_truth_sha256'] or sha(pred_path)!=row['prediction_sha256']:
                        raise ValueError('Canonical image pair hash changed')
                    with Image.open(gt_path) as image:
                        gt = image.convert('RGB')
                    with Image.open(pred_path) as image:
                        pred = image.convert('RGB')
                    if gt.size != pred.size:
                        raise ValueError('Canonical reference/prediction grids differ')
                    digest = hashlib.sha256(gt.tobytes()).hexdigest()
                    if pixel_hash is not None and digest != pixel_hash:
                        raise ValueError('Reference pixels differ across canonical methods')
                    reference, pixel_hash = gt, digest
                    native_pair = Image.new('RGB',(gt.width*2,gt.height));native_pair.paste(gt,(0,0));native_pair.paste(pred,(gt.width,0))
                    native_pair.save(output/'pairs'/f'{panel_id}_{code}.png')
                    predictions.append((code,pred))
                    checkpoint = str(Path(raw['checkpoint']).resolve())
                    if checkpoint not in checkpoint_hashes:
                        checkpoint_hashes[checkpoint] = sha(Path(checkpoint))
                    record.update(ground_truth_path=str(gt_path),ground_truth_sha256=sha(gt_path),prediction_path=str(pred_path),
                                  prediction_sha256=sha(pred_path),reference_pixel_sha256=digest,size=list(gt.size),
                                  checkpoint=raw['checkpoint'],step=raw['step'],config_sha256=raw['config_sha256'],
                                  checkpoint_sha256=checkpoint_hashes[checkpoint],
                                  source_image=row.get('image_filename'),source_image_sha256=row.get('source_sha256'),
                                  blinded_pair=f'pairs/{panel_id}_{code}.png',
                                  blinded_pair_sha256=sha(output/'pairs'/f'{panel_id}_{code}.png'),
                                  metrics={k:row[k] for k in ['dreamsim','psnr','ssim','lpips']})
                else:
                    unavailable.append(code);predictions.append((code,None))
                    record.update(reason='Target has no scored prediction; unavailable, not an artifact label',
                                  calibration_failure=result.get('failure'),calibration_failure_sha256=result.get('failure_sha256'))
                sources.append(record)
                ratings.append(dict(panel_id=panel_id,code=code,available=available,reviewer='',reviewed=False,severity=None,
                                    **{tag:None for tag in TAGS},comments=''))
            if reference is None:
                reference_path=Path(cells[0]['reference_pack'])/target
                with Image.open(reference_path) as image:
                    reference=image.convert('RGB')
            predictions=[(code,pred if pred is not None else placeholder(reference.size)) for code,pred in predictions]
            title=' / '.join(map(str,group))+' / '+stem
            path=output/'panels'/f'{panel_id}.png'
            draw_panel(path,title,reference,predictions,notice='CANONICAL v2: exact scored references and predictions; unavailable targets remain explicit.',
                       footer=['Rate A-F in the review page.','Use each exact native pair.','Labels shuffle independently','for every panel.','','Unavailable is not an artifact.','No AI labels are supplied.'])
            panels.append(dict(panel_id=panel_id,title=title,panel=f'panels/{panel_id}.png',codes=list('ABCDEF'),unavailable_codes=unavailable))
            provenance.append(dict(panel_id=panel_id,panel_sha256=sha(path),sources=sources))
    meta=dict(package='paper1_human_review_canonical_v2',evidence_status='canonical_v2',summary_sha256=summary_hash,
              manifest_sha256=sha(manifest_path),selection=('All designated targets, including every six-method common target and unavailable-calibration target; no metric ranking' if target_selection == 'all_designated' else 'First/middle/last lexicographically sorted designated targets; no metric ranking'),
              target_selection=target_selection,
              budgets=budgets,seeds=seeds,waiting_groups=waiting)
    (output/'keys/blind_key.json').write_text(json.dumps(dict(meta=meta,keys=keys),indent=2)+'\n')
    (output/'keys/provenance_manifest.json').write_text(json.dumps(dict(meta=meta,panels=provenance),indent=2)+'\n')
    (output/'ratings_template.json').write_text(json.dumps(dict(**meta,ratings=ratings),indent=2)+'\n')
    stream=io.StringIO();fields=['panel_id','code','available','reviewer','reviewed','severity']+TAGS+['comments']
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(ratings)
    (output/'ratings_template.csv').write_text(stream.getvalue())
    (output/'index.html').write_text(review_html(panels,summary_hash))
    (output/'review_status.json').write_text(json.dumps(dict(**meta,panels=len(panels),predictions=len(ratings),available_predictions=sum(r['available'] for r in ratings)),indent=2)+'\n')
    print(json.dumps(dict(output=str(output),panels=len(panels),predictions=len(ratings),waiting_groups=len(waiting)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=HERE/'experiment_manifest_v2.json')
    parser.add_argument('--summary',type=Path,default=HERE/'results_v2/summary.csv')
    parser.add_argument('--output',type=Path,default=ARTIFACTS/'human_review_canonical_v2')
    parser.add_argument('--budgets',type=int,nargs='+',default=[100])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--target-selection',choices=['first_middle_last','all_designated'],default='first_middle_last')
    parser.add_argument('--resume-identical',action='store_true',help='Reuse existing PNGs only after exact regenerated-pixel comparison')
    args=parser.parse_args()
    original_save = Image.Image.save
    if args.resume_identical:
        def save_identical(image,path,*positional,**keywords):
            path = Path(path)
            if path.exists():
                with Image.open(path) as previous:
                    previous = previous.convert('RGB')
                    if previous.size != image.size or previous.tobytes() != image.convert('RGB').tobytes():
                        raise ValueError(f'Existing review PNG differs from regenerated exact pixels: {path}')
                return
            return original_save(image,path,*positional,**keywords)
        Image.Image.save = save_identical
    try:
        build(args.manifest,args.summary,args.output,args.budgets,args.seeds,args.target_selection)
        (args.output/'machine_failure.json').unlink(missing_ok=True)
    except Exception as error:
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'machine_failure.json').write_text(json.dumps(dict(status='failed',operation='canonical_human_review_build',error=repr(error),traceback=traceback.format_exc()),indent=2)+'\n')
        raise
    finally:
        Image.Image.save = original_save
