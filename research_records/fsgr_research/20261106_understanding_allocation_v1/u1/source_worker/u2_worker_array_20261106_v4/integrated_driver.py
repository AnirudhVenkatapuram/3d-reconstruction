"""Source-pinned U2 candidate composition; NO launch or training path."""
import contextlib,hashlib,inspect,json,sys
from dataclasses import dataclass
from pathlib import Path
from campaign_worker import build,task_row
from worker_skeleton import NotReleased
from resource_guard import resource_scope,check_population
from composition import record_donor_with_guard, OPS_SHA, DEFAULT_SHA
from lifecycle import abort_marker_sink

FEATURE_STRATEGY_SHA='425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def verify_snapshot(snapshot_dir,expected_manifest_sha):
    root=Path(snapshot_dir).resolve();manifest=root/'SOURCE_PIN.json'
    if sha(manifest)!=expected_manifest_sha:raise RuntimeError('candidate source manifest hash changed')
    declared=json.loads(manifest.read_text())
    if not isinstance(declared,dict) or set(declared)!={p.name for pattern in ('*.py','*.slurm') for p in root.glob(pattern)}:
        raise RuntimeError('candidate source snapshot file set mismatch')
    for name,digest in declared.items():
        p=(root/name).resolve()
        if p.parent!=root or sha(p)!=digest:raise RuntimeError('candidate source file changed: '+name)
    # Defend against importing a same-named driver from a different snapshot.
    if Path(__file__).resolve().parent!=root:raise RuntimeError('driver imported outside pinned snapshot')
    local_names=('campaign_worker','pinned_driver','worker_skeleton','resource_guard','composition','guided_shadow','frozen_topology_replay','lifecycle','eight_arm_worker','audited_sources','adapter','route_reference','map_candidate','frozen_attention_priority','real_prefix_restore','teacher_data_guard','task_receipts','campaign_lock','iteration_guard','feature_probe','scoped_feature_probe','state_transaction','correctness_failure','device_policy','bounded_correctness','refinement_schedule','parent_observer','lineage_witness','source_coverage','event_compare','event_receipts','probe_paths','setup_guard','run_probe','array_entry','prepare_array')
    for name in local_names:
        module=sys.modules.get(name)
        if module is not None and (getattr(module,'__file__',None) is None or Path(module.__file__).resolve().parent!=root):
            raise RuntimeError('candidate module imported outside snapshot: '+name)
    return declared

@dataclass(frozen=True)
class PausedCandidate:
    row:dict
    config:object
    trainer_class:type
    build_receipt:dict
    snapshot_dir:Path
    snapshot_sha:str

def prepare(row,*,snapshot_dir,expected_manifest_sha):
    verify_snapshot(snapshot_dir,expected_manifest_sha)
    if row!=task_row(row.get('capture'),row.get('seed'),row.get('repeat'),row.get('arm')):raise RuntimeError('task row identity mismatch')
    config,trainer,receipt=build(row)
    if config._target is not trainer or getattr(trainer.train_iteration,'__u2_guard__',None)!='hard-stop-v1':raise RuntimeError('paused trainer target missing')
    if receipt.get('execution')!='HARD_BLOCKED':raise RuntimeError('worker is not hard-blocked')
    verify_snapshot(snapshot_dir,expected_manifest_sha)
    return PausedCandidate(dict(row),config,trainer,receipt,Path(snapshot_dir).resolve(),expected_manifest_sha)

def _require_setup(candidate,trainer):
    if getattr(trainer,'_u2_probe_discarded',False):raise RuntimeError('discarded probe task cannot continue')
    paused=candidate.trainer_class
    correctness=paused.__dict__.get('_u2_correctness_class')
    actual=type(trainer)
    allowed=(actual is paused or (isinstance(correctness,type) and actual is correctness and
             correctness.__bases__==(paused,) and 'train_iteration' not in correctness.__dict__ and
             'train' in correctness.__dict__))
    if not allowed or getattr(actual.train_iteration,'__u2_guard__',None)!='hard-stop-v1':
        raise RuntimeError('trainer is not the source-pinned paused or designated correctness class')
    receipt=getattr(trainer,'_u2_restored_receipt',{})
    if not all(receipt.get(k) is True for k in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified')):
        raise RuntimeError('full restored-state and first-forward receipt required')
    arm=candidate.row['arm']
    if arm in ('S','F','R','FA') and not getattr(trainer,'_u2_teacher_guard_receipt',None):raise RuntimeError('teacher/data guard is missing')
    if arm in ('S','F','R') and not getattr(getattr(trainer,'_u2_adapter',None),'installed',False):raise RuntimeError('feature routing adapter missing')
    if arm=='FA' and not getattr(getattr(trainer,'_u2_fa_route_adapter',None),'installed',False):raise RuntimeError('FA extra backward adapter missing')
    if arm in ('A','T','FA') and not getattr(trainer,'_u2_map_receipt',None):raise RuntimeError('map/strategy adapter missing')

def check_boundary(model,task_id,sink):
    return check_population(model.gauss_params,task_id=task_id,step=model.step,sink=sink)

@contextlib.contextmanager
def guarded_recording(candidate,trainer,*,task_dir,owner_sha256,slurm_id):
    """Scoped mock/correctness preparation only; does not invoke training."""
    verify_snapshot(candidate.snapshot_dir,candidate.snapshot_sha);_require_setup(candidate,trainer)
    row=candidate.row;task=Path(task_dir)
    if task.resolve()!=Path(row['output_dir']).resolve():raise RuntimeError('task output path differs from identity')
    sink=abort_marker_sink(task,task_id=row['task_id'],owner_sha256=owner_sha256,slurm_id=slurm_id)
    model=trainer.pipeline.model
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:raise RuntimeError('gsplat topology source changed')
    check_boundary(model,row['task_id'],sink)
    donor=row['repeat']==0 and row['arm'] in ('Z','A')
    if donor:
        if row['arm']=='Z':
            from gsplat.strategy.default import DefaultStrategy
            strategy_class=DefaultStrategy
        else:
            strategy_class=type(model.strategy)
            source=inspect.getsourcefile(strategy_class)
            if strategy_class.__name__!='FeatureSteeredStrategy' or source is None or sha(source)!=FEATURE_STRATEGY_SHA:
                raise RuntimeError('guided strategy class/source differs')
        # This scope records only when actual operations are invoked externally;
        # the paused Trainer itself cannot execute a training step.
        with record_donor_with_guard(model,task_id=row['task_id'],donor_tape_dir=task/'donor_tape',expected_strategy_class=strategy_class,abort_sink=sink) as tape:
            yield {'tape':tape,'donor':True,'pre_step_check':lambda:check_boundary(model,row['task_id'],sink)}
    else:
        with resource_scope(ops,default,model,task_id=row['task_id'],sink=sink):
            yield {'tape':None,'donor':False,'pre_step_check':lambda:check_boundary(model,row['task_id'],sink)}

def launch(*args,**kwargs):raise NotReleased('U2 integrated candidate cannot launch')
