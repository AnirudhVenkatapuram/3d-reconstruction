"""Collect all declared endpoints after each frozen study's collector completes."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics,subprocess

ROOT=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
CAMPAIGN=ROOT/'20261029_remaining_tests_campaign_v1'
STAGES={
    'paired_shift':ROOT/'20261029_t02_paired_shift_v2',
    't04_replication':ROOT/'20261029_t04_dropout_diagnostic_replication_v1',
    'feature_budget':ROOT/'20261029_t02_feature_budget_completion_v1',
    'feature_zero_control':ROOT/'20261029_t02_feature_budget_zero_control_v1',
}

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')


def schedule():
    if (CAMPAIGN/'final_report_submission.json').exists():raise RuntimeError('Already scheduled')
    deps=[];receipts={}
    for name,stage in STAGES.items():
        if sha(stage/'PLAN.json')!=read(CAMPAIGN/'DECLARATION.json')['stages'][name]['plan_sha256']:raise RuntimeError('Campaign stage plan changed')
        e=read(stage/'execution.json');receipts[name]=e
        if 'collect' in e['jobs']:deps.append(e['jobs']['collect']['job_id'])
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=standard','--cpus-per-task=2','--mem=16G','--time=00:30:00','--job-name=fsgr_remaining_final_report',
        '--output='+str(CAMPAIGN/'final_%j.out'),'--error='+str(CAMPAIGN/'final_%j.err')]
    if deps:cmd+=['--dependency=afterany:'+':'.join(deps),'--kill-on-invalid-dep=yes']
    cmd+=[str(CAMPAIGN/'report.sh')]
    r=subprocess.run(cmd,text=True,capture_output=True,check=True)
    write(CAMPAIGN/'final_report_submission.json',dict(job_id=r.stdout.strip().split(';')[0],command=cmd,study_receipts_at_release=receipts,no_quality_based_selection=True))


def collect():
    rows=[];parameter_digest=None
    for name,stage in STAGES.items():
        if sha(stage/'PLAN.json')!=read(CAMPAIGN/'DECLARATION.json')['stages'][name]['plan_sha256']:raise RuntimeError('Campaign stage plan changed')
        p=read(stage/'PLAN.json')
        for t in p['tasks']:
            if name=='paired_shift':out=stage/'full'/f'seed{t["seed"]}'/t['arm'];protocol='heldout';budget=100;seed=t['seed']
            elif name=='t04_replication':out=Path(t['case'])/t['arm'];protocol='heldout';budget=100;seed=t['seed']
            else:out=Path(p['cases'][t['case']])/t['arm'];protocol=t['protocol'];budget=t['budget'];seed=42
            row=dict(study=name,capture='t04' if name=='t04_replication' else 't02',protocol=protocol,budget=budget,seed=seed,arm=t['arm'],output=str(out),status='incomplete')
            try:
                audit=read(out/('PAIRED_AUDIT.json' if name=='paired_shift' else 'component_audit.json'))
                if audit.get('final_step',audit.get('iterations',0)-1)!=29999:raise RuntimeError('Not final30k')
                metrics=read(out/'validation/metrics_dreamsim.json')
                if metrics['step']!=29999 or metrics.get('reporting_test_scored') is not False:raise RuntimeError('Invalid validation endpoint')
                digest=hashlib.sha256(json.dumps(metrics['dreamsim_source']['parameter_sha256'],sort_keys=True).encode()).hexdigest()
                if parameter_digest is None:parameter_digest=digest
                if digest!=parameter_digest:raise RuntimeError('DreamSim weights differ across cohorts')
                for image in metrics['per_image']:
                    for prefix,key in [('gt','ground_truth_sha256'),('pred','prediction_sha256')]:
                        if sha(out/'validation/pairs'/f'{prefix}_{image["image_stem"]}.png')!=image[key]:raise RuntimeError('Scored PNG changed')
                row.update(status='complete',aggregate=metrics['aggregate'],per_image=metrics['per_image'],metrics_sha256=sha(out/'validation/metrics_dreamsim.json'),audit_sha256=sha(out/('PAIRED_AUDIT.json' if name=='paired_shift' else 'component_audit.json')))
            except Exception as error:
                row['error']=repr(error)
                row['failures']={f.name:read(f) for f in out.glob('*FAILURE.json')}
            rows.append(row)
    groups={}
    for r in rows:
        key=(r['study'],r['capture'],r['protocol'],r['budget'],r['arm']);groups.setdefault(key,[]).append(r)
    summary=[]
    for key,items in groups.items():
        complete=[r for r in items if r['status']=='complete']
        summary.append(dict(study=key[0],capture=key[1],protocol=key[2],budget=key[3],arm=key[4],completed=len(complete),expected=len(items),
            mean={k:statistics.mean(r['aggregate'][k] for r in complete) for k in ['dreamsim','psnr','ssim','lpips']} if complete else None))
    write(CAMPAIGN/'RESULTS.json',dict(rows=rows,summary=summary,expected=78,completed=sum(r['status']=='complete' for r in rows),
        dreamsim_parameter_digest=parameter_digest,reporting_test_scored=False,significance_claim=False,automatic_method_promotion=False))
    with (CAMPAIGN/'endpoints.csv').open('w',newline='') as f:
        fields=['study','capture','protocol','budget','seed','arm','status','dreamsim','psnr','ssim','lpips'];w=csv.DictWriter(f,fields);w.writeheader()
        for r in rows:w.writerow({**{k:r[k] for k in fields if k in r},**{k:r.get('aggregate',{}).get(k,'') for k in ['dreamsim','psnr','ssim','lpips']}})
    lines=['# Remaining tests: collected endpoints','','Every declared fit is retained, including failures. Means with incomplete coverage are explicitly marked. Three seeds within one capture and the one-seed feature block do not establish independent-scene generalization. No automatic winner or paper claim.','','| Study | Protocol | Budget | Arm | Complete/expected | DreamSim |','|---|---|---:|---|---:|---:|']
    for s in summary:lines.append('| '+' | '.join([s['study'],s['protocol'],str(s['budget']),s['arm'],f'{s["completed"]}/{s["expected"]}',f'{s["mean"]["dreamsim"]:.6f}' if s['mean'] else 'unavailable'])+' |')
    (CAMPAIGN/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--schedule',action='store_true');a=p.parse_args()
    schedule() if a.schedule else collect()
