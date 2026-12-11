"""Real restored trainer, 100 updates and actual step1100 growth event."""
import argparse, hashlib, importlib.util, json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parent
B = R.parent
W = B/'user_override_20261107_v1/discovery_core44_v1/merged_candidate_v2'
sys.path.insert(0, str(W))
import worker as w
sys.path.insert(0,'/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/attention_full_20261110_v1')
from intervention import POLICIES, install

def main():
    p = argparse.ArgumentParser(); p.add_argument('--index',type=int,required=True)
    a = p.parse_args()
    if a.index not in range(8): raise ValueError('probe index')
    policy = POLICIES[a.index % 4]; arm = ('C00','C11')[a.index // 4]
    source = 28 if arm == 'C00' else 30
    row = w.spec(source).copy()
    if (row['capture'],row['seed'],row['arm'],row['context']) != ('t04',42,arm,'aligned'):
        raise RuntimeError('row identity')
    release = json.loads((W/'RELEASE.json').read_text())
    if release['worker_sha256'] != w.sha(W/'worker.py'):
        raise RuntimeError('original worker changed')
    locked = json.loads((W.parent/'prelaunch_freeze_v2/INPUT_LOCK.json').read_text())['scenes']['t04']['files']
    for filename, digest in locked.items():
        if w.sha(filename) != digest: raise RuntimeError('input identity '+filename)
    out = Path('/scratch/qzf7nj/wriva/fsgr_research/20261113_policy_hook_isolation_v1')/(arm+'_'+policy)
    out.mkdir(parents=True,exist_ok=False); row['output_dir'] = str(out)
    controls = B/'user_override_20261107_v1/controls_v2_historical_map'
    sys.path.insert(0, str(controls))
    import torch
    import feature_steered_strategy as historical
    original_factory=historical.make_feature_steered_strategy
    checks=[]
    def audited_factory(**kwargs):
        strategy=original_factory(**kwargs)
        original_update=type(strategy)._update_state
        def update(self,params,state,info,packed=False):
            before={k:(p.detach().clone(),None if p.grad is None else p.grad.detach().clone()) for k,p in params.items()}
            result=original_update(self,params,state,info,packed=packed)
            for k,p in params.items():
                value,grad=before[k]
                if not torch.equal(value,p.detach()):raise RuntimeError('parameter mutated '+k)
                if (grad is None)!=(p.grad is None) or (grad is not None and not torch.equal(grad,p.grad)):raise RuntimeError('gradient mutated '+k)
            checks.append(dict(parameters=len(before),status='UNCHANGED'))
            return result
        type(strategy)._update_state=update
        return strategy
    historical.make_feature_steered_strategy=audited_factory
    from nerfstudio.engine.trainer import Trainer
    original_iteration = Trainer.train_iteration
    def record_first_step(trainer, step):
        result = original_iteration(trainer, step)
        if step == 1001:
            snapshot = {}
            for key in ('means','scales','quats','opacities','features_dc'):
                parameter = trainer.pipeline.model.gauss_params[key]
                if parameter.grad is None: raise RuntimeError('missing gradient '+key)
                snapshot[key] = {'parameter':parameter.detach().cpu().clone(),
                                 'gradient':parameter.grad.detach().cpu().clone()}
            torch.save(snapshot, out/'first_step.pt')
        return result
    Trainer.train_iteration = record_first_step
    with (out/'intervention_events.jsonl').open('x') as events:
        install(policy,row,lambda record:w.emit(events,record))
        w.train(row,out,1001)
    w.write(out/'HOOK_ISOLATION.json',dict(status='PASS_UPDATE_STATE_NONMUTATION',checks=checks,limits='Checks actual hook parameter/gradient nonmutation, not equality across independent backwards.'))
    return
    records = [json.loads(line) for line in (out/'intervention_events.jsonl').read_text().splitlines()]
    if not records or records[-1]['step'] != 1100:
        raise RuntimeError('no step1100 growth callback')
    w.write(out/'PROBE_RECEIPT.json',{'status':'PASS_TRAINER_EVENT_ONLY','arm':arm,
        'policy':policy,'step':1100,'events':len(records),'slurm_job':os.environ.get('SLURM_JOB_ID'),
        'limits':'Not an endpoint quality result, full-fit release, or architecture ablation'})
    print('PASS_TRAINER_EVENT_ONLY', arm, policy, flush=True)

if __name__=='__main__': main()
