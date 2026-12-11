"""Route final collection after all correctness gates; retain every declared fit."""
from pathlib import Path
import argparse,hashlib,json,statistics,subprocess,collections

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
OUT=Path(__file__).resolve().parent
STAGES={'growth_t02':ROOT/'20261101_t02_paired_growth_attribution_v1',
        'growth_t04':ROOT/'20261101_t04_paired_growth_attribution_v1',
        'feature_interactions':ROOT/'20261101_feature_interactions_replication_v1',
        'feature_graph_zero':ROOT/'20261101_feature_graph_zero_control_v1'}
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')


def schedule():
    if (OUT/'ATTRIBUTION_REPORT_SUBMISSION.json').exists():raise RuntimeError('Already scheduled')
    jobs=[];receipts={}
    for name,stage in STAGES.items():
        assert sha(stage/'PLAN.json')==read(OUT/'NEW_CAMPAIGN_DECLARATION.json')['stages'][name]['plan_sha256']
        receipts[name]=read(stage/'execution.json')
        if 'collect' in receipts[name]['jobs']:jobs.append(receipts[name]['jobs']['collect']['job_id'])
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=standard','--cpus-per-task=2','--mem=16G','--time=00:30:00','--job-name=fsgr_attribution_final',f'--output={OUT}/attribution_final_%j.out',f'--error={OUT}/attribution_final_%j.err']
    if jobs:cmd+=['--dependency=afterany:'+':'.join(jobs),'--kill-on-invalid-dep=yes']
    cmd+=[str(OUT/'attribution_final.sh')];r=subprocess.run(cmd,text=True,capture_output=True,check=True)
    write(OUT/'ATTRIBUTION_REPORT_SUBMISSION.json',dict(job_id=r.stdout.strip().split(';')[0],command=cmd,receipts=receipts,no_automatic_method_promotion=True))


def first_divergences(a,b):
    result={}
    if not a.exists() or not b.exists():return dict(status='trace_missing')
    with a.open() as fa,b.open() as fb:
        for la,lb in zip(fa,fb):
            x,y=json.loads(la),json.loads(lb)
            if x['step']!=y['step']:raise RuntimeError('Trace steps differ')
            if x['stem']!=y['stem'] and 'camera' not in result:result['camera']=dict(step=x['step'],reference=x['stem'],candidate=y['stem'])
            if x['loss']!=y['loss'] and 'loss' not in result:result['loss']=dict(step=x['step'],reference=x['loss'],candidate=y['loss'],delta=y['loss']-x['loss'])
            if x['count']!=y['count'] and 'population' not in result:result['population']=dict(step=x['step'],reference=x['count'],candidate=y['count'])
            if 'loss' in result and 'population' in result:break
    return result


def collect():
    rows=[];traces=[]
    for name,stage in STAGES.items():
        assert sha(stage/'PLAN.json')==read(OUT/'NEW_CAMPAIGN_DECLARATION.json')['stages'][name]['plan_sha256']
        p=read(stage/'PLAN.json')
        for t in p['tasks']:
            growth=name.startswith('growth')
            directory=stage/'full'/f'seed{t["seed"]}'/t['arm'] if growth else Path(p['cases'][t['case']])/t['arm']
            row=dict(study=name,capture=p.get('capture','t02'),protocol='heldout' if growth else t['protocol'],seed=t['seed'],arm=t['arm'],directory=str(directory),status='incomplete')
            try:
                audit=read(directory/('PAIRED_AUDIT.json' if growth else 'component_audit.json'));metrics=read(directory/'validation/metrics_dreamsim.json')
                assert audit.get('final_step',audit.get('iterations',0)-1)==29999 and metrics['step']==29999 and metrics['reporting_test_scored'] is False
                if name=='feature_graph_zero':assert audit['statistics']['zero_feature_gradient_steps']==30000 and audit['statistics']['actual_feature_rgb_gradient_norm_after_zero']==0
                for x in metrics['per_image']:
                    for prefix,key in [('pred','prediction_sha256'),('gt','ground_truth_sha256')]:assert sha(directory/'validation/pairs'/f'{prefix}_{x["image_stem"]}.png')==x[key]
                row.update(status='complete',metrics=metrics,audit=audit)
            except Exception as error:row['error']=repr(error)
            rows.append(row)
        if name.startswith('growth'):
            for seed in [42,43,44]:
                directory=stage/'full'/f'seed{seed}'
                for candidate,reference in [('native_repeat','native'),('disabled','native'),('disabled_repeat','disabled'),('quota_uniform','native'),('quota_error','quota_uniform'),('quota_shifted','quota_uniform'),('threshold_shifted','threshold_aligned')]:
                    traces.append(dict(study=name,seed=seed,candidate=candidate,reference=reference,first_differences=first_divergences(directory/reference/'training_trace.jsonl',directory/candidate/'training_trace.jsonl')))
    assert len(rows)==94
    groups=collections.defaultdict(list)
    for r in rows:groups[(r['study'],r['protocol'],r['arm'])].append(r)
    summary=[]
    for (study,protocol,arm),g in groups.items():
        complete=[r for r in g if r['status']=='complete'];summary.append(dict(study=study,protocol=protocol,arm=arm,completed=len(complete),expected=len(g),
            dreamsim=statistics.mean(r['metrics']['aggregate']['dreamsim'] for r in complete) if complete else None))
    write(OUT/'NEW_ATTRIBUTION_RESULTS.json',dict(rows=rows,summary=summary,trace_comparisons=traces,completed=sum(r['status']=='complete' for r in rows),expected=94,reporting_test_scored=False,automatic_method_promotion=False,significance_claim=False))
    lines=['# New component-attribution results','','Every declared endpoint and negative outcome retained. Trace divergences and native/wrapper repeats are descriptive diagnostics, not confidence intervals or proof of learned information.','','| Study | Protocol | Arm | Complete | DreamSim ↓ |','|---|---|---|---:|---:|']
    for s in summary:lines.append(f'| {s["study"]} | {s["protocol"]} | {s["arm"]} | {s["completed"]}/{s["expected"]} | '+(f'{s["dreamsim"]:.6f}' if s['dreamsim'] is not None else 'unavailable')+' |')
    (OUT/'NEW_ATTRIBUTION_RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--schedule',action='store_true');a=p.parse_args();schedule() if a.schedule else collect()
