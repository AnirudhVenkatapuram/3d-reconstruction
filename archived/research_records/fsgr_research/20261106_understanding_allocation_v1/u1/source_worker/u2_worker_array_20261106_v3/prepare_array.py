"""Prepare but never submit the sole U2 correctness array."""
import argparse,json,math
from pathlib import Path
from types import SimpleNamespace
from correctness_release import TRUST_PATH,_read_pinned,validate_binding
from refinement_schedule import FrozenSchedule
from integrated_driver import verify_snapshot
from worker_skeleton import NotReleased
from probe_paths import ROOT,PROBE
from task_receipts import sha

def plan(manifest,spec,script,log_dir):
    probes=manifest.get('probes')
    if manifest.get('phase')!='U2' or manifest.get('mode')!='correctness' or not isinstance(probes,list) or not 1<=len(probes)<=8:raise NotReleased('invalid probe inventory')
    if any(type(p.get('max_gpu_seconds')) is not int or p['max_gpu_seconds']<=0 for p in probes):raise NotReleased('invalid probe time')
    minutes=math.ceil(max(p['max_gpu_seconds'] for p in probes)/60)
    shared=spec.get('shared_preparation_max_gpu_seconds')
    if type(shared) is not int or shared<0 or len(probes)*minutes*60+shared>14400:raise NotReleased('array reservation exceeds correctness cap')
    script=Path(script).resolve();log_dir=Path(log_dir).resolve()
    if not script.is_file() or not log_dir.is_dir():raise NotReleased('script and prepared log directory required')
    return ['sbatch','--parsable','--account=ml_at_uva','--partition=gpu','--constraint=a6000','--gres=gpu:1','--cpus-per-task=4','--mem=64G',f'--array=0-{len(probes)-1}%2',f'--time={minutes}',f'--output={log_dir}/u2-correctness-%A_%a.out',f'--error={log_dir}/u2-correctness-%A_%a.err',str(script)]

def verify_prepared_inputs(manifest,spec,*,root=ROOT):
    locks=spec.get('input_locks',{});owners=spec.get('probe_owner_sha256',{})
    for probe in manifest['probes']:
        ident=probe.get('id');task=probe.get('task_id')
        if not isinstance(ident,str) or not PROBE.fullmatch(ident) or not isinstance(task,str) or Path(task).name!=task:raise NotReleased('invalid probe or task identity')
        entry=locks.get(task);owner_sha=owners.get(ident)
        if not isinstance(entry,dict) or set(entry)!={'path','sha256'} or not isinstance(owner_sha,str) or len(owner_sha)!=64:raise NotReleased('probe input/owner lock missing')
        lock=_read_pinned(entry['path'],entry['sha256'])
        owner=Path(root)/ident/task/'OWNER.json'
        if sha(owner)!=owner_sha:raise NotReleased('probe owner hash differs')
        data=json.loads(owner.read_text())
        if data.get('task_id')!=task or data.get('lock')!=lock:raise NotReleased('probe owner/input lock differs')

def main(log_dir):
    trust=json.loads(TRUST_PATH.read_text());manifest=_read_pinned(trust['manifest_path'],trust['manifest_sha256']);spec=_read_pinned(trust['spec_path'],trust['spec_sha256'])
    source=Path(__file__).resolve().parent;verify_snapshot(source,trust['source_manifest_sha256'])
    probes=manifest.get('probes',[])
    for p in probes:
        candidate=SimpleNamespace(snapshot_sha=trust['source_manifest_sha256'],row={'task_id':p['task_id']})
        validate_binding(candidate,FrozenSchedule(p['start_step'],p['end_step'],p['event_step']))
    verify_prepared_inputs(manifest,spec)
    command=plan(manifest,spec,source/'probe_array.slurm',log_dir)
    print(json.dumps({'status':'PREPARED_NOT_SUBMITTED','sbatch_argv':command,'warning':'Reconcile complete live project GPU inventory and cooperative coordination before submission; this script does not enforce other sessions.'},indent=2))
    return command

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--log-dir',required=True);a=p.parse_args();main(a.log_dir)
