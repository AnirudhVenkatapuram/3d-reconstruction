#!/usr/bin/env python3
"""Audit completed canonical Nerfacto cells and build an explicitly partial review.

One panel holds three calibration sources times two target-exposure tracks.
This is not a Nerfacto/Splatfacto comparison and contains no automatic ratings.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image
from build_canonical_review import placeholder, review_html
from build_human_review import TAGS, draw_panel, sha

HERE=Path(__file__).resolve().parent
ARTIFACTS=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication')
METRICS=['dreamsim','psnr','ssim','lpips']


def audit(summary_path):
    with summary_path.open() as stream:
        summary=list(csv.DictReader(stream))
    completed=[r for r in summary if r['status']=='complete']
    payloads={};checks=[]
    for row in completed:
        path=Path(row['metric_path'])
        assert sha(path)==row['metric_sha256'],path
        raw=json.loads(path.read_text())
        assert raw['schema_version']==2 and len(raw['per_image'])==int(row['n_scored'])==raw['num_images']
        assert raw['aggregate']['dreamsim_type']=='open_clip_vitb32' and raw['aggregate']['dreamsim_version']=='0.2.1'
        assert len({x['image_stem'] for x in raw['per_image']})==len(raw['per_image'])
        for name in METRICS:
            values=[x[name] for x in raw['per_image']]
            assert all(math.isfinite(x) for x in values)
            assert abs(statistics.mean(values)-float(row[name]))<1e-7
            assert abs(statistics.mean(values)-raw['aggregate'][name])<1e-7
            assert abs(statistics.pstdev(values)-raw['aggregate'][name+'_std'])<1e-7
        config=Path(raw['checkpoint']).parent.parent/'config.yml'
        assert sha(config)==raw['config_sha256']==row['config_sha256']
        payloads[row['cell_id']]=raw
        checks.append(dict(cell_id=row['cell_id'],renderer=row['renderer'],metric_path=str(path),metric_sha256=sha(path),config_path=str(config),config_sha256=sha(config)))
    nerf=[r for r in completed if r['renderer']=='nerfacto']
    common={scene:sorted(set.intersection(*[{x['image_stem'] for x in payloads[r['cell_id']]['per_image']} for r in nerf if r['scene']==scene])) for scene in sorted({r['scene'] for r in nerf})}
    groups=defaultdict(dict)
    for row in nerf:
        scene=row['scene'];raw=payloads[row['cell_id']]
        by_stem={x['image_stem']:x for x in raw['per_image']}
        groups[(scene,row['pose_source'],int(row['budget']))][(row['track'],int(row['seed']))]={name:statistics.mean(by_stem[s][name] for s in common[scene]) for name in METRICS}
    comparisons=[]
    for (scene,pose,budget),values in sorted(groups.items()):
        seeds=sorted({seed for track,seed in values})
        assert seeds==[42,43,44] and all((track,seed) in values for track in ['reconstruction','heldout'] for seed in seeds)
        contrasts={}
        for name in METRICS:
            reconstruction=[values[('reconstruction',s)][name] for s in seeds]
            heldout=[values[('heldout',s)][name] for s in seeds]
            gap=[h-r for h,r in zip(heldout,reconstruction)]
            contrasts[name]=dict(reconstruction_mean=statistics.mean(reconstruction),reconstruction_seed_sd=statistics.stdev(reconstruction),
                                 heldout_mean=statistics.mean(heldout),heldout_seed_sd=statistics.stdev(heldout),
                                 heldout_minus_reconstruction_mean=statistics.mean(gap),heldout_minus_reconstruction_seed_sd=statistics.stdev(gap),
                                 paired_seed_gaps=dict(zip(map(str,seeds),gap)))
        comparisons.append(dict(scene=scene,pose_source=pose,budget=budget,n_common=len(common[scene]),n_designated=int(next(r for r in nerf if r['scene']==scene)['n_designated']),common_stems=common[scene],metrics=contrasts))
    original=HERE/'results_v2/assessment_20261027/nerfacto_common_support.json'
    reproduced=0
    if original.exists():
        previous=json.loads(original.read_text())
        assert previous['summary_sha256']==sha(summary_path)
        by_key={(r['scene'],r['pose_source'],r['budget']):r for r in previous['rows']}
        for row in comparisons:
            old=by_key[(row['scene'],row['pose_source'],row['budget'])]
            assert old['common_stems']==row['common_stems']
            for name,value in row['metrics']['dreamsim'].items():
                if not isinstance(value,dict): assert abs(value-old[name])<1e-12,(name,value,old[name])
            reproduced+=1
    result=dict(date='2026-10-27',scope='Current canonical Nerfacto only; two captures, one site; no rendering-representation inference',summary_sha256=sha(summary_path),
                completed_metric_files_checked=len(checks),complete_nerfacto_cells=len(nerf),other_complete_renderers=sorted({r['renderer'] for r in completed if r['renderer']!='nerfacto'}),
                all_raw_metric_means_and_view_sd_reproduced=True,all_config_hashes_matched=True,previous_common_support_rows_reproduced=reproduced,
                common_support=common,comparisons=comparisons,source_checks=checks)
    return result,summary,payloads


def build(args):
    output=args.output.resolve()
    if output==HERE.parents[1] or HERE.parents[1] in output.parents:
        raise ValueError('Image package must remain outside git')
    for folder in ['panels','pairs','keys']:
        (output/folder).mkdir(parents=True,exist_ok=True)
    verified,summary,payloads=audit(args.summary)
    manifest=json.loads(args.manifest.read_text())
    cells=[c for c in manifest['cells'] if c['scene']==args.scene and c['budget']==args.budget and c['seed']==args.seed and c['renderer']=='nerfacto']
    assert len(cells)==6 and len({(c['track'],c['pose_source']) for c in cells})==6
    rows={r['cell_id']:r for r in summary}
    assert all(rows[c['cell_id']]['status']=='complete' for c in cells),'Selected Nerfacto group is incomplete'
    targets={tuple(c['scoring_filenames']) for c in cells};assert len(targets)==1
    targets=sorted(next(iter(targets)));targets=[targets[i] for i in sorted({0,len(targets)//2,len(targets)-1})]
    panels=[];ratings=[];keys=[];provenance=[]
    for target in targets:
        stem=Path(target).stem;panel_id=f'nerfacto_partial_{args.scene}_{args.budget}_s{args.seed}_{stem}'
        shuffled=sorted(cells,key=lambda c:(c['pose_source'],c['track']))
        random.Random(int(hashlib.sha256(panel_id.encode()).hexdigest()[:16],16)).shuffle(shuffled)
        predictions=[];unavailable=[];sources=[];reference=None;reference_hash=None
        for code,cell in zip('ABCDEF',shuffled):
            row=rows[cell['cell_id']];raw=payloads[cell['cell_id']]
            matches=[r for r in raw['per_image'] if r['image_stem']==stem];assert len(matches)<=1
            available=bool(matches)
            key=dict(panel_id=panel_id,code=code,cell_id=cell['cell_id'],renderer='nerfacto',pose_source=cell['pose_source'],track=cell['track'])
            keys.append(key)
            record=dict(**key,available=available,metric_path=row['metric_path'],metric_sha256=row['metric_sha256'])
            if available:
                source=matches[0];pair_dir=Path(row['metric_path']).parent/'pairs'
                gt_path=pair_dir/f'gt_{stem}.png';pred_path=pair_dir/f'pred_{stem}.png'
                assert sha(gt_path)==source['ground_truth_sha256'] and sha(pred_path)==source['prediction_sha256']
                with Image.open(gt_path) as image: gt=image.convert('RGB')
                with Image.open(pred_path) as image: pred=image.convert('RGB')
                assert gt.size==pred.size==(source['width'],source['height'])
                digest=hashlib.sha256(gt.tobytes()).hexdigest()
                assert reference_hash is None or digest==reference_hash,'Reference pixels differ across selected cells'
                reference,reference_hash=gt,digest
                pair=Image.new('RGB',(2*gt.width,gt.height));pair.paste(gt,(0,0));pair.paste(pred,(gt.width,0));pair_path=output/'pairs'/f'{panel_id}_{code}.png';pair.save(pair_path)
                predictions.append((code,pred))
                record.update(ground_truth_path=str(gt_path),ground_truth_sha256=sha(gt_path),prediction_path=str(pred_path),prediction_sha256=sha(pred_path),
                              source_image=source['image_filename'],source_sha256=source['source_sha256'],reference_pixel_sha256=digest,
                              checkpoint=raw['checkpoint'],checkpoint_sha256=sha(Path(raw['checkpoint'])),step=raw['step'],config_sha256=raw['config_sha256'],
                              pair_path=str(pair_path.relative_to(output)),pair_sha256=sha(pair_path),metrics={name:source[name] for name in METRICS})
            else:
                unavailable.append(code);predictions.append((code,None));record['reason']='Designated target not registered/scored by this calibration source; unavailable, not an artifact rating'
            sources.append(record)
            ratings.append(dict(panel_id=panel_id,code=code,available=available,reviewer='',reviewed=False,severity=None,**{tag:None for tag in TAGS},comments=''))
        assert reference is not None
        predictions=[(code,pred if pred is not None else placeholder(reference.size)) for code,pred in predictions]
        title=f'Nerfacto ONLY / {args.scene} / {args.budget}% support / seed {args.seed} / {stem}'
        path=output/'panels'/f'{panel_id}.png'
        draw_panel(path,title,reference,predictions,
                   notice='CURRENT canonical NeRF-only preview: three calibration sources x two target-exposure tracks. No 3DGS results.',
                   footer=['Rate A-F in the review page.','All predictions are Nerfacto.','Three calibration sources x','recreation / renderer-held-out.','','Labels shuffle per panel.','Unavailable is not an artifact.','No AI labels are supplied.'])
        panels.append(dict(panel_id=panel_id,title=title,panel=f'panels/{panel_id}.png',codes=list('ABCDEF'),unavailable_codes=unavailable))
        provenance.append(dict(panel_id=panel_id,panel_sha256=sha(path),sources=sources))
    meta=dict(package='paper1_nerfacto_partial_review_20261027',evidence_status='canonical_nerfacto_partial_v2',summary_sha256=sha(args.summary),manifest_sha256=sha(args.manifest),
              scope='Nerfacto only: three calibration pipelines by recreation/renderer-held-out exposure; not a NeRF versus 3DGS comparison',
              selection='First/middle/last lexicographically sorted designated targets; no metric selection',scene=args.scene,budget=args.budget,seed=args.seed)
    page=review_html(panels,sha(args.summary))
    page=page.replace('canonical human verification','current Nerfacto-only verification').replace('Canonical v2 evidence.','Current canonical Nerfacto-only preview.')
    page=page.replace('Panels use actual completed checkpoints and exact scored image pairs.','All six predictions use Nerfacto: three calibration sources crossed with recreation and renderer-held-out fitting. These are actual completed canonical checkpoints, not historical pilots. This package supports no NeRF/3DGS comparison.')
    page=page.replace("evidence_status:'canonical_v2'","evidence_status:'canonical_nerfacto_partial_v2'").replace('paper1_human_review_canonical_v2','paper1_nerfacto_partial_review_20261027')
    page=page.replace('paper1-human-review-canonical-v2-','paper1-nerfacto-partial-review-20261027-')
    (output/'index.html').write_text(page)
    (output/'ratings_template.json').write_text(json.dumps(dict(**meta,ratings=ratings),indent=2)+'\n')
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(ratings[0]));writer.writeheader();writer.writerows(ratings);(output/'ratings_template.csv').write_text(stream.getvalue())
    (output/'keys/blind_key.json').write_text(json.dumps(dict(meta=meta,keys=keys),indent=2)+'\n')
    (output/'keys/provenance_manifest.json').write_text(json.dumps(dict(meta=meta,panels=provenance),indent=2)+'\n')
    (output/'independent_raw_verification.json').write_text(json.dumps(verified,indent=2)+'\n')
    (output/'review_status.json').write_text(json.dumps(dict(**meta,panels=len(panels),prediction_slots=len(ratings),available_predictions=sum(r['available'] for r in ratings),human_ratings_completed=0),indent=2)+'\n')
    print(json.dumps(dict(index=str(output/'index.html'),panels=len(panels),prediction_slots=len(ratings),available_predictions=sum(r['available'] for r in ratings),raw_files_checked=verified['completed_metric_files_checked']),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path,default=HERE/'results_v2/summary.csv')
    parser.add_argument('--manifest',type=Path,default=HERE/'experiment_manifest_v2.json')
    parser.add_argument('--output',type=Path,default=ARTIFACTS/'nerfacto_partial_review_20261027')
    parser.add_argument('--scene',default='t02');parser.add_argument('--budget',type=int,default=100);parser.add_argument('--seed',type=int,default=42)
    build(parser.parse_args())
