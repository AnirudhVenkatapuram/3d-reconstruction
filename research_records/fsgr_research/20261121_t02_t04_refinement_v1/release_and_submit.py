"""CPU gate: submit endpoints only after actual correctness and fresh evaluation."""
import hashlib,json,subprocess,datetime,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def main():
    for path,digest in json.loads((ROOT/'CONTROLLER_LOCK.json').read_text())['files'].items():
        if sha(path)!=digest:raise RuntimeError('controller or collector source changed '+path)
    spec=json.loads((ROOT/'SPEC.json').read_text())
    if (ROOT/'FULL_SUBMITTED.json').exists() or (ROOT/'RELEASE.json').exists():
        raise RuntimeError('Release or submission already recorded; inspect, do not duplicate')
    smoke=json.loads((ROOT/'SMOKE_AUDIT.json').read_text())
    assert smoke['status']=='PASS_CORRECTNESS_ONLY' and not smoke['failures']
    root=Path(spec['output_root'])/'fresh_smoke_evaluation'
    fresh=[]
    for index in spec['smoke_indices']:
        row=spec['rows'][index]
        p=root/row['task_id']/'FRESH_EVALUATION_RECEIPT.json'
        receipt=json.loads(p.read_text())
        assert receipt['status']=='PASS_FRESH_PROCESS_EVALUATION'
        assert receipt['row']==row
        fresh.append({'path':str(p),'sha256':sha(p)})
    for lockname in ('LOCK.json','ENDPOINT_ANALYSIS_LOCK.json','FRESH_EVAL_LOCK.json'):
        for path,digest in json.loads((ROOT/lockname).read_text())['files'].items():
            assert sha(path)==digest,path
    accounting=subprocess.check_output(['sacct','-X','-n','-P','-j','23292163,23292414',
             '--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    lines=[line.split('|') for line in accounting.splitlines() if line.strip()]
    assert len(lines)==12 and all(line[1]=='COMPLETED' and line[2]=='0:0' for line in lines),accounting
    used=sum(int(line[3]) for line in lines)/3600.
    assert used+24 <=26,used
    queue=subprocess.check_output(['squeue','-u',subprocess.check_output(['id','-un'],text=True).strip(),
                                  '-o','%.18i %.12a %.30j %.9T %.10M %R'],text=True)
    (ROOT/'PRE_RELEASE_ACCOUNTING.txt').write_text(accounting)
    (ROOT/'PRE_RELEASE_QUEUE.txt').write_text(queue)
    release={'status':'RELEASED_12','spec_sha256':sha(ROOT/'SPEC.json'),
             'smoke_audit_sha256':sha(ROOT/'SMOKE_AUDIT.json'),'fresh_evaluations':fresh,
             'completed_diagnostic_gpu_hours':used,'endpoint_gpu_hours_ceiling':24,
             'total_scope_gpu_hours_ceiling':26,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'limits':'Component discovery only; no full paper reproduction or confirmed artifact removal.'}
    with (ROOT/'RELEASE.json').open('x') as f:json.dump(release,f,indent=2)
    command=['sbatch','--parsable','--time=02:00:00','--array=0-11','--job-name=t02t04_refinement',
             '--output='+str(ROOT/'fit_%A_%a.out'),'--error='+str(ROOT/'fit_%A_%a.err'),str(ROOT/'endpoint.slurm')]
    result=subprocess.check_output(command,text=True).strip()
    with (ROOT/'FULL_SUBMITTED.json').open('x') as f:json.dump({'job_id':result.split(';')[0],'command':command,'release_sha256':sha(ROOT/'RELEASE.json')},f,indent=2)
    collector=['sbatch','--parsable','--account=ml_at_uva','--partition=standard',
               '--cpus-per-task=2','--mem=16G','--time=00:30:00',
               '--dependency=afterany:'+result.split(';')[0],'--job-name=refinement_audit',
               '--output='+str(ROOT/'collector_%j.out'),'--error='+str(ROOT/'collector_%j.err'),
               '--wrap','python '+str(ROOT/'collect.py')]
    collector_id=subprocess.check_output(collector,text=True).strip()
    with (ROOT/'COLLECTOR_SUBMITTED.json').open('x') as f:json.dump({'job_id':collector_id.split(';')[0],'command':collector},f,indent=2)
    print(result)
if __name__=='__main__':main()
