"""Preserve all endpoints, paired contrasts and crop conflicts; no phase release."""
import json,math,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
spec=json.loads((ROOT/'SPEC.json').read_text());out=Path(spec['output_root'])/'fits'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
for path,digest in json.loads((ROOT/'CONTROLLER_LOCK.json').read_text())['files'].items():
    if sha(path)!=digest:raise RuntimeError('collector source changed '+path)
rows=[];valid={}
for row in spec['rows']:
    path=out/row['task_id']
    try:
        receipt=json.loads((path/'FIT_RECEIPT.json').read_text())
        score=json.loads((path/'evaluation_summary.json').read_text())
        regions=json.loads((path/'evaluation/fixed_regions.json').read_text())
        assert receipt['status']=='SCORED' and receipt['end']==29999
        assert receipt['row']==row
        assert sha(path/'evaluation_summary.json')==receipt['evaluation_sha256']
        train=json.loads((path/'training_receipt.json').read_text())
        assert train['status']=='TRAIN_COMPLETE' and train['step']==29999
        assert sha(path/'step-000029999.ckpt')==train['checkpoint']['sha256']
        assert sha(path/'sidecar.pt')==train['sidecar_sha256']
        assert score['step']==29999 and score['split']=='validation'
        views=5 if row['capture']=='t02' else 15
        assert len(score['per_view'])==views and len(regions['rows'])==9*views
        assert len({(r['view'],r['tile']) for r in regions['rows']})==9*views
        assert all(math.isfinite(r['dreamsim']) for r in regions['rows'])
        item=dict(row,status='PASS_ENDPOINT',metrics={k:v for k,v in score.items() if k!='per_view'},regions=regions['rows'])
        valid[row['capture'],row['seed'],row['component']]=item
    except Exception as e:item=dict(row,status='MISSING_OR_FAILED',error=repr(e),output_dir=str(path))
    rows.append(item)
contrasts=[]
for scene in ('t02','t04'):
    for seed in (42,43):
        baseline=valid.get((scene,seed,'abs_native'))
        for comp in ('signed','clone_opacity'):
            treatment=valid.get((scene,seed,comp))
            if baseline is None or treatment is None:continue
            metrics={k:treatment['metrics'][k]-baseline['metrics'][k] for k in
                     ('dreamsim_mean','worst_20_percent_dreamsim','psnr','ssim','lpips','gaussian_count')}
            b={(r['view'],r['tile']):r for r in baseline['regions']}
            local=[{'view':r['view'],'tile':r['tile'],**{k:r[k]-b[r['view'],r['tile']][k] for k in ('dreamsim','psnr_8bit','reference_gradient_mae')}} for r in treatment['regions']]
            contrasts.append({'capture':scene,'seed':seed,'component':comp,'treatment_minus_abs_native':metrics,'regions':local})
result={'status':'ALL_12_VALIDATED' if len(valid)==12 else 'FAIL_OR_GAP','rows':rows,'contrasts':contrasts,
        'limits':['Two captures at one site; not fresh confirmation.','Two seeds descriptive, not independent sites.',
                  'No causal failure diagnosis from metric changes alone.','Preserve all tile/full-view and metric conflicts.',
                  'Signed contrast changes threshold and aggregation jointly.','Clone component is not entire paper.',
                  'Common historical absgrad prefix; no from-scratch full paper reproduction.']}
with (ROOT/'ENDPOINT_AUDIT.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
print(json.dumps({'status':result['status'],'valid_endpoints':len(valid),'contrasts':len(contrasts)}))
