#!/usr/bin/env python3
"""U3 source-pinned preflight and control integration; execution unreleased.

No scientific training, fitting, GPU operations, scheduler submission or release
is available in this candidate. Real checkpoints and event forks need separate
frozen child specs and correctness receipts.
"""
import hashlib,json,re,sys
from pathlib import Path

BASE=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1')
PLAN=BASE/'PLANNED_TASKS.jsonl'
CONTROLS=BASE/'u1/source_worker/u3_candidate_v1'
REPLAY=BASE/'u1/source_worker/u3_guarded_replay_v1'
CONTROL_PINS={'u3_design.py':'ac502c13d595d614ad3a1bac32e59be811bf09f1ef5b212509aa94855e50b0fd','typed_counts.py':'9abab3447b825ecbe2561c8c0aeef051be672edc890076ce478125a17466ff61'}
REPLAY_PIN='8345baf251a5288a956bb5a08ae766cf42d06120a45914204cf55538204f99c8'
HEXSHA=re.compile(r'^[0-9a-f]{64}$')
class Refused(RuntimeError):pass

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()

def _module(name,root):
 if str(root) not in sys.path:sys.path.insert(0,str(root))
 import importlib
 mod=importlib.import_module(name)
 if Path(mod.__file__).resolve().parent!=root.resolve():raise Refused('wrong source module '+name)
 return mod

def verify_sources():
 for name,expected in CONTROL_PINS.items():
  if sha(CONTROLS/name)!=expected:raise Refused('control source changed: '+name)
 if sha(REPLAY/'SOURCE_PIN.json')!=REPLAY_PIN:raise Refused('replay snapshot changed')
 r=_module('replay_scope',REPLAY);r.verify_snapshot(REPLAY_PIN)
 controls=_module('u3_design',CONTROLS)
 typed=sys.modules.get('typed_counts')
 if typed is None or Path(typed.__file__).resolve()!=(CONTROLS/'typed_counts.py').resolve() or sha(typed.__file__)!=CONTROL_PINS['typed_counts.py']:
  raise Refused('wrong typed-count dependency')
 return controls,r

def planned_row(task_id,*,expected_plan_sha):
 if not HEXSHA.fullmatch(str(expected_plan_sha)) or sha(PLAN)!=expected_plan_sha:raise Refused('master manifest hash mismatch')
 rows=[json.loads(line) for line in PLAN.read_text().splitlines() if line.strip()]
 matches=[r for r in rows if r.get('phase')=='U3' and r.get('task_id')==task_id]
 if len(matches)!=1:raise Refused('unknown/duplicate U3 task')
 r=matches[0]
 if r.get('status')!='NOT_RELEASED' or r.get('scene') not in ('t02','t04') or r.get('seed') not in (42,43):raise Refused('unexpected U3 row')
 return r

def replay_identity(row):
 match=re.fullmatch(r'replay_([ZA])_feature([01])',str(row.get('arm','')))
 if row.get('kind')!='full' or not match or row.get('repeat') not in (0,1):raise Refused('invalid replay row')
 c=row['scene'];s=row['seed'];rep=row['repeat'];donor=match.group(1);feature='on' if match.group(2)=='1' else 'off'
 expected=f'U3-{c}-{s}-{rep}-replay_{donor}_feature{match.group(2)}'
 if row['task_id']!=expected:raise Refused('replay task identity mismatch')
 return {'task_id':expected,'internal_task_id':f'U3a-{c}-s{s}-{donor}-{feature}-r{rep}',
         'donor_task_id':f'U2-{c}-{s}-0-{donor}','feature':feature,'map_reinjection':False,'oracle_diagnostic':True}

def fork_identity(row):
 if row.get('kind')!='short' or row.get('event') not in (3000,10000):raise Refused('invalid fork row or unresolved event schedule')
 arm=row.get('arm');rep=row.get('repeat')
 allowed={('gradient',0):'gradient',('gradient',1):'gradient_repeat',('aligned',0):'aligned',('shifted',0):'shifted',('uniform_random',0):'uniform'}
 if (arm,rep) not in allowed:raise Refused('invalid fork arm')
 c=row['scene'];s=row['seed'];event=row['event'];expected=f'U3-{c}-{s}-{rep}-{arm}-{event}'
 if row['task_id']!=expected:raise Refused('fork task identity mismatch')
 return {'task_id':expected,'native_donor':f'U2-{c}-{s}-0-N','selection':allowed[(arm,rep)],'event_step':event,'continuation_steps':500}

def preflight(task_id,*,expected_plan_sha,donor_tape=None,donor_manifest_sha=None,donor_receipt=None,donor_receipt_sha=None):
 controls,_=verify_sources();row=planned_row(task_id,expected_plan_sha=expected_plan_sha)
 if row['kind']=='full':
  identity=replay_identity(row)
  if any(x is None for x in (donor_tape,donor_manifest_sha,donor_receipt,donor_receipt_sha)):raise Refused('prescribed donor tape and receipt required')
  if not HEXSHA.fullmatch(str(donor_receipt_sha)) or sha(donor_receipt)!=donor_receipt_sha:raise Refused('donor receipt hash mismatch')
  receipt=json.loads(Path(donor_receipt).read_text())
  if receipt.get('task_id')!=identity['donor_task_id'] or receipt.get('status')!='COMPLETE_VALID' or receipt.get('tape_manifest_sha256')!=donor_manifest_sha:raise Refused('prescribed repeat0 donor receipt mismatch')
  identity['tape_audit']=controls.validate_donor_tape(donor_tape,expected_manifest_sha=donor_manifest_sha)
 else:identity=fork_identity(row)
 identity.update(status='PREFLIGHT_ONLY_NOT_RELEASED',scientific_run=False,gpu_verified=False)
 return identity

def replay_context(*args,**kwargs):
 raise Refused('U3 is NOT_RELEASED; no Trainer integration or scientific execution')

def execute(*args,**kwargs):
 raise Refused('U3 is NOT_RELEASED; frozen specs and U2 gate required')

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--task-id',required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--donor-tape');p.add_argument('--donor-manifest-sha256');p.add_argument('--donor-receipt');p.add_argument('--donor-receipt-sha256');args=p.parse_args()
 try:print(json.dumps(preflight(args.task_id,expected_plan_sha=args.plan_sha256,donor_tape=args.donor_tape,donor_manifest_sha=args.donor_manifest_sha256,donor_receipt=args.donor_receipt,donor_receipt_sha=args.donor_receipt_sha256),indent=2,sort_keys=True))
 except Exception as e:print(f'PREFLIGHT_REFUSED: {type(e).__name__}: {e}',file=sys.stderr);sys.exit(1)

# The continuation is implemented separately from the U2 record/resource
# scope. It must never nest that scope: guarded replay owns the gsplat aliases.
U3_TRUST=BASE/'u1/U3_REPLAY_TRUST.json'

def _released_contract(*,expected_trust_sha,task_id):
    if not HEXSHA.fullmatch(str(expected_trust_sha)) or sha(U3_TRUST)!=expected_trust_sha:
        raise Refused('missing or mismatched master U3 trust receipt')
    trust=json.loads(U3_TRUST.read_text())
    if trust.get('issued_by')!='master' or trust.get('phase')!='U3' or trust.get('decision')!='CORRECTNESS_RELEASE':
        raise Refused('U3 correctness has not been released')
    if trust.get('worker_sha256')!=sha(__file__) or trust.get('replay_snapshot_sha256')!=REPLAY_PIN:
        raise Refused('U3 worker or guarded replay source not pinned')
    for key in ('u1_decision','u2_decision','spec','manifest'):
        item=trust.get(key)
        if not isinstance(item,dict) or set(item)!={'path','sha256'} or not HEXSHA.fullmatch(str(item['sha256'])) or sha(item['path'])!=item['sha256']:
            raise Refused('unverified '+key)
    u1=json.loads(Path(trust['u1_decision']['path']).read_text());u2=json.loads(Path(trust['u2_decision']['path']).read_text())
    spec=json.loads(Path(trust['spec']['path']).read_text());manifest=json.loads(Path(trust['manifest']['path']).read_text())
    if u1.get('decision')!='PASS' or u2.get('decision')!='PASS_TO_U3':raise Refused('prior phase decision is not passing')
    if spec.get('phase')!='U3' or spec.get('status')!='FROZEN' or spec.get('gpu_hour_cap')!=38 or spec.get('global_gpu_concurrency')!=2 or manifest.get('phase')!='U3' or manifest.get('mode')!='correctness':raise Refused('U3 frozen correctness documents and phase caps required')
    rows=manifest.get('tasks')
    if not isinstance(rows,list) or not 1<=len(rows)<=4 or any(not isinstance(r,dict) for r in rows):
        raise Refused('invalid U3 correctness probe inventory')
    ids=[r.get('task_id') for r in rows]
    if len(set(ids))!=len(ids):raise Refused('duplicate correctness tasks')
    shared=spec.get('shared_preparation_max_gpu_seconds')
    if type(shared) is not int or shared<0 or any(type(r.get('max_gpu_seconds')) is not int or r['max_gpu_seconds']<=0 for r in rows):
        raise Refused('invalid correctness resource bounds')
    if sum(r['max_gpu_seconds'] for r in rows)+shared>7200:raise Refused('U3 correctness cap exceeded')
    matches=[r for r in rows if r.get('task_id')==task_id]
    if len(matches)!=1:raise Refused('correctness task not uniquely authorized')
    task=matches[0]
    if type(task.get('start_step')) is not int or type(task.get('end_step')) is not int or task['start_step']!=1001 or not 1001<=task['end_step']<=29999:
        raise Refused('invalid frozen correctness step bounds')
    if type(task.get('max_gpu_seconds')) is not int or not 0<task['max_gpu_seconds']<=7200:raise Refused('invalid correctness resource bound')
    return task


def trainer_replay_scope(trainer,task_id,*,expected_trust_sha,expected_plan_sha,donor_tape,donor_manifest_sha,donor_receipt,donor_receipt_sha,output_dir,abort_sink):
    """Return real guarded replay scope after frozen U1/U2/U3 checks.

    Does not start Trainer, call a training iteration or submit jobs. Caller must
    verify and restore complete checkpoint/sidecar and compare first RGB/loss
    before invoking this function; only actual paired FSGR wrapper S/F routes
    without map injection are accepted. U3 trust receipt does not exist yet.
    """
    task=_released_contract(expected_trust_sha=expected_trust_sha,task_id=task_id)
    identity=preflight(task_id,expected_plan_sha=expected_plan_sha,donor_tape=donor_tape,donor_manifest_sha=donor_manifest_sha,donor_receipt=donor_receipt,donor_receipt_sha=donor_receipt_sha)
    if identity.get('feature') not in ('on','off') or identity['donor_task_id']!=task.get('donor_task_id'):
        raise Refused('frozen donor/feature mismatch')
    if task.get('master_plan_sha256')!=expected_plan_sha or task.get('donor_manifest_sha256')!=donor_manifest_sha or task.get('donor_receipt_sha256')!=donor_receipt_sha:
        raise Refused('donor or task source is not the frozen selection')
    if not Path(output_dir).is_absolute() or Path(output_dir).resolve()!=Path(task.get('output_dir','')).resolve() or Path(output_dir).exists():
        raise Refused('frozen new output path required')
    model=trainer.pipeline.model
    if type(model).__name__!='FsgrModel' or not model.training or trainer._start_step!=1001:
        raise Refused('actual restored common FSGR wrapper required')
    restored=getattr(trainer,'_u2_restored_receipt',None)
    if not isinstance(restored,dict) or any(restored.get(k) is not True for k in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified')):
        raise Refused('complete restore and first forward receipt required')
    if any(not HEXSHA.fullmatch(str(task.get(k,''))) or restored.get(k)!=task[k] for k in ('checkpoint_sha256','sidecar_sha256')):
        raise Refused('restored source does not match frozen task')
    adapter=getattr(trainer,'_u2_adapter',None);expected_route='F' if identity['feature']=='on' else 'S'
    if not getattr(adapter,'installed',False) or getattr(adapter,'route',None)!=expected_route:
        raise Refused('common feature computation path mismatch')
    if getattr(model.strategy,'saliency_lambda',0)!=0 or model.config.densify_saliency_lambda!=0:
        raise Refused('map reinjection forbidden during replay')
    if not callable(abort_sink):raise Refused('resource-abort sink required')
    _,replay=verify_sources()
    from gsplat.strategy.default import DefaultStrategy
    if type(model.strategy) is not DefaultStrategy:raise Refused('common native density strategy required')
    return replay.replay_scope(model,task_id=identity['internal_task_id'],reference_dir=donor_tape,
        expected_reference_sha=donor_manifest_sha,donor_receipt_path=donor_receipt,
        expected_donor_receipt_sha=donor_receipt_sha,expected_snapshot_sha=REPLAY_PIN,
        output_dir=output_dir,expected_strategy_class=DefaultStrategy,abort_sink=abort_sink)


def _run_replay_iterations(trainer, task, tape, *, original_iteration, before_location, after_location, guard, monotonic):
    """Run the frozen replay schedule with actual Trainer callbacks.

    This private primitive is reachable by real runs only from the gated
    correctness function below. All failures propagate; an incomplete tape is
    never finished as a valid result.
    """
    start,end=task['start_step'],task['end_step']
    if start!=1001 or not start<=end<=29999:raise Refused('invalid bounded steps')
    if not callable(original_iteration) or not callable(monotonic):raise Refused('invalid trainer execution primitives')
    deadline=monotonic()+task['max_gpu_seconds'];steps=0
    for step in range(start,end+1):
        if monotonic()>=deadline:raise TimeoutError('U3 correctness GPU time exhausted')
        trainer.step=step
        trainer.pipeline.train()
        for callback in trainer.callbacks:callback.run_callback_at_location(step,location=before_location)
        if trainer.pipeline.model.step!=step:raise Refused('model step callback did not run')
        guard.initial()
        loss,loss_dict,metrics=original_iteration(trainer,step)
        import torch
        if not isinstance(loss,torch.Tensor) or loss.numel()!=1 or not bool(torch.isfinite(loss).all()):raise Refused('nonfinite or invalid training loss')
        if not isinstance(loss_dict,dict) or not isinstance(metrics,dict):raise Refused('unexpected trainer return')
        for callback in trainer.callbacks:callback.run_callback_at_location(step,location=after_location)
        guard.initial();steps+=1
    result=tape.finish()
    if result.get('mode')!='replay' or result.get('exact_event_count_rng_checks') is not True:raise Refused('incomplete replay')
    return {'mode':'U3_CORRECTNESS_ONLY','status':'REPLAY_COMPLETED_NOT_AUDITED','start_step':start,'end_step':end,'steps':steps,'quality_result':False,'heldout_scored':False,'tape_operations':result.get('total_operations'),'tape_phases':len(result.get('phases',[]))}


def run_replay_correctness(trainer,task_id,*,expected_trust_sha,expected_plan_sha,donor_tape,donor_manifest_sha,donor_receipt,donor_receipt_sha,output_dir,abort_sink):
    """Run a released bounded U3 replay diagnostic on a prepared real Trainer.

    This function neither constructs a Trainer nor submits Slurm jobs. No U3
    correctness release exists. It never runs a full-science mode or evaluates
    held-out images; the master must collect output and Slurm evidence.
    """
    import os,time,torch
    task=_released_contract(expected_trust_sha=expected_trust_sha,task_id=task_id)
    if os.environ.get('SLURM_JOB_ACCOUNT')!='ml_at_uva' or not os.environ.get('SLURM_JOB_PARTITION','').startswith('gpu'):
        raise Refused('scheduled ml_at_uva GPU task required')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!='NVIDIA RTX A6000':
        raise Refused('one actual NVIDIA RTX A6000 required')
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.engine.callbacks import TrainingCallbackLocation
    cls=type(trainer);original=cls.__dict__.get('_u2_original_train_iteration')
    if original is not Trainer.train_iteration or cls.train_iteration.__dict__.get('__u2_guard__')!='hard-stop-v1':
        raise Refused('pinned paused Trainer/original iteration mismatch')
    identity=preflight(task_id,expected_plan_sha=expected_plan_sha,donor_tape=donor_tape,donor_manifest_sha=donor_manifest_sha,donor_receipt=donor_receipt,donor_receipt_sha=donor_receipt_sha)
    scope=trainer_replay_scope(trainer,task_id,expected_trust_sha=expected_trust_sha,expected_plan_sha=expected_plan_sha,
        donor_tape=donor_tape,donor_manifest_sha=donor_manifest_sha,donor_receipt=donor_receipt,
        donor_receipt_sha=donor_receipt_sha,output_dir=output_dir,abort_sink=abort_sink)
    _,replay=verify_sources()
    from guard import Guard
    guard=Guard(trainer.pipeline.model,identity['internal_task_id'],abort_sink)
    try:
        with scope as tape:
            result=_run_replay_iterations(trainer,task,tape,original_iteration=original,
                before_location=TrainingCallbackLocation.BEFORE_TRAIN_ITERATION,
                after_location=TrainingCallbackLocation.AFTER_TRAIN_ITERATION,
                guard=guard,monotonic=time.monotonic)
        return result
    except BaseException:
        trainer._u3_probe_discarded=True
        raise
