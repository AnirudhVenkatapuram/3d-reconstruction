"""One bounded, release-gated U2 correctness probe. No full-fit entrypoint.

Master must freeze the source/input locks and write the U1 and correctness
release documents. This script neither submits jobs nor creates those files.
"""
import argparse,hashlib,json,os,re,time
from pathlib import Path

import torch
from correctness_release import TRUST_PATH, authorize_correctness, _read_pinned
from campaign_worker import all_rows, initialization_guard
from integrated_driver import prepare, verify_snapshot
from probe_paths import bind_probe
from refinement_schedule import FrozenSchedule
from task_receipts import validate_lock, sha, _exclusive_json
from bounded_correctness import run
from event_receipts import write_event
from worker_skeleton import NotReleased
from setup_guard import record_probe_failure


def slurm_identity(env):
    raw=env.get('SLURM_JOB_ID','');array_job=env.get('SLURM_ARRAY_JOB_ID');array_task=env.get('SLURM_ARRAY_TASK_ID')
    if not re.fullmatch(r'\d+',raw) or (array_job is None)!=(array_task is None):raise NotReleased('invalid Slurm identity')
    if array_job is not None and (not re.fullmatch(r'\d+',array_job) or not re.fullmatch(r'\d+',array_task)):raise NotReleased('invalid Slurm array identity')
    return raw,(f'{array_job}_{array_task}' if array_job is not None else raw)


def device_receipt(probe_id,task_id,job,raw_job,partition,input_sha,source_sha,gpu_type):
    return {'phase':'U2','mode':'correctness','probe_id':probe_id,'task_id':task_id,'slurm_id':job,'account':'ml_at_uva','partition':partition,'gpu_type':gpu_type,'slurm_job_id':raw_job,'input_lock_sha256':input_sha,'source_manifest_sha256':source_sha}


def run_probe(probe_id):
    start=time.monotonic()
    if not re.fullmatch(r'U2-probe-[A-Za-z0-9][A-Za-z0-9_-]{0,47}',probe_id):raise NotReleased('invalid probe identity')
    raw_job,job=slurm_identity(os.environ)
    if os.environ.get('SLURM_JOB_ACCOUNT')!='ml_at_uva' or not os.environ.get('SLURM_JOB_PARTITION','').startswith('gpu'):
        raise NotReleased('GPU Slurm job on ml_at_uva required')
    trust=json.loads(TRUST_PATH.read_text())
    manifest=_read_pinned(trust['manifest_path'],trust['manifest_sha256'])
    spec=_read_pinned(trust['spec_path'],trust['spec_sha256'])
    matches=[p for p in manifest.get('probes',[]) if p.get('id')==probe_id]
    if len(matches)!=1:raise NotReleased('probe absent or duplicate in frozen manifest')
    probe=matches[0]
    rows=[r for r in all_rows() if r['task_id']==probe['task_id']]
    if len(rows)!=1:raise NotReleased('unknown base scientific task')
    source=Path(__file__).resolve().parent
    candidate=prepare(rows[0],snapshot_dir=source,expected_manifest_sha=trust['source_manifest_sha256'])
    candidate,paths=bind_probe(candidate,probe,manifest)
    bounds=FrozenSchedule(probe['start_step'],probe['end_step'],probe['event_step'])
    binding=authorize_correctness(release=None,candidate=candidate,bounds=bounds)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!='NVIDIA RTX A6000':
        raise NotReleased('one actual NVIDIA RTX A6000 required')
    locks=spec.get('input_locks',{});owners=spec.get('probe_owner_sha256',{})
    entry=locks.get(candidate.row['task_id']);owner_sha=owners.get(probe_id)
    if not isinstance(entry,dict) or set(entry)!={'path','sha256'}:raise NotReleased('frozen input lock missing')
    lock_path=Path(entry['path']);raw=lock_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise NotReleased('input lock identity differs')
    lock=json.loads(raw);validate_lock(lock)
    task=Path(paths['output_dir']);owner=task/'OWNER.json'
    if not isinstance(owner_sha,str) or len(owner_sha)!=64 or sha(owner)!=owner_sha:raise NotReleased('frozen probe owner differs')
    owner_obj=json.loads(owner.read_text())
    if owner_obj.get('task_id')!=candidate.row['task_id'] or owner_obj.get('lock')!=lock:raise NotReleased('probe owner/input mismatch')
    with record_probe_failure(task,candidate.row['task_id'],owner_sha,job):
        deadline=start+probe['max_gpu_seconds']
        if time.monotonic()>=deadline:raise TimeoutError('probe time exhausted during preparation')
        _exclusive_json(task/'DEVICE.json',device_receipt(probe_id,candidate.row['task_id'],job,raw_job,os.environ['SLURM_JOB_PARTITION'],entry['sha256'],candidate.snapshot_sha,torch.cuda.get_device_name(0)))
        from nerfstudio.models.splatfacto import SplatfactoModel
        from nerfstudio.engine.callbacks import TrainingCallback,TrainingCallbackLocation
        trainer_class=candidate.trainer_class.__dict__.get('_u2_correctness_class')
        if trainer_class is None:raise NotReleased('correctness trainer missing')
        candidate.config._target=trainer_class
        init=[]
        with initialization_guard(candidate.build_receipt,SplatfactoModel,lambda value:init.append(value)):
            trainer=candidate.config.setup(local_rank=0,world_size=1)
            trainer.setup(test_mode='val')
        if len(init)!=1:raise RuntimeError('initialization ledger missing or duplicated')
        _exclusive_json(task/'INITIALIZATION.json',init[0])
        result=run(candidate,trainer,bounds,release=None,task_dir=task,owner_sha256=owner_sha,slurm_id=job,callback_type=TrainingCallback,before_location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION,after_location=TrainingCallbackLocation.AFTER_TRAIN_ITERATION,require_feature_gradient=candidate.row['arm'] in ('F','R','S','FA'),deadline=deadline)
        event=result.pop('conditional_event')
        result.pop('parent_masks')
        event_sha=None
        if event is not None:
            event_sha=write_event(task,owner_sha,job,event,spec_sha=binding['spec_sha256'],manifest_sha=binding['manifest_sha256'],input_sha=entry['sha256'])
        result.update({'phase':'U2','mode':'correctness','status':'PROBE_OUTPUT_NOT_YET_AUDITED','probe_id':probe_id,'task_id':candidate.row['task_id'],'slurm_id':job,'device':'NVIDIA RTX A6000','event_sha256':event_sha,'elapsed_wall_seconds':time.monotonic()-start,'spec_sha256':binding['spec_sha256'],'manifest_sha256':binding['manifest_sha256'],'source_manifest_sha256':candidate.snapshot_sha,'input_lock_sha256':entry['sha256']})
        _exclusive_json(task/'PROBE_RESULT.json',result)
        verify_snapshot(source,candidate.snapshot_sha)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--probe-id',required=True)
    run_probe(parser.parse_args().probe_id)
