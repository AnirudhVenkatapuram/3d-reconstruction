"""Versioned native component experiment with gated smoke/full stages."""
import argparse, hashlib, json, os, sys, time, traceback, types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / '20261106_fsgr_benefit_harm_v1'
WORKER = BASE / 'user_override_20261107_v1/discovery_core44_v1/merged_candidate_v2'
sys.path.insert(0, str(WORKER))
import worker as w
from component import corrected_duplicate

def locked():
    lock = json.loads((ROOT/'LOCK.json').read_text())
    for name, digest in lock['files'].items():
        if w.sha(name) != digest:
            raise RuntimeError('source/input changed: '+name)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage', choices=('smoke','train','eval'), required=True)
    p.add_argument('--index', type=int, required=True)
    a=p.parse_args(); locked()
    spec=json.loads((ROOT/'SPEC.json').read_text())
    row=spec['rows'][a.index]
    if row['index'] != a.index: raise RuntimeError('row identity')
    original=w.spec(row['source_core_row'])
    assert original['arm']=='N' and original['context']=='off'
    task=dict(original,task_id=row['task_id'],component=row['component'])
    end=1100 if a.stage=='smoke' else 29999
    out=Path(spec['output_root'])/('smoke' if a.stage=='smoke' else 'fits')/row['task_id']
    out.parent.mkdir(parents=True,exist_ok=True)
    if a.stage!='eval': out.mkdir(exist_ok=False)
    if a.stage!='smoke':
        release=json.loads((ROOT/'RELEASE.json').read_text())
        if release['status']!='RELEASED_12' or release['spec_sha256']!=w.sha(ROOT/'SPEC.json'):
            raise RuntimeError('no full-fit correctness release')
    original_create=w.create
    operation_stats={'clone_calls':0,'clones':0}
    def create(task, target, **kwargs):
        result=original_create(task,target,**kwargs)
        if kwargs.get('evaluation'): return result
        import torch
        from fsgr.research.paired_state import state_digest
        trainer=result[0]; model=trainer.pipeline.model
        if row['component']=='signed':
            model.config.use_absgrad=False
            model.strategy.absgrad=False
            model.strategy.grow_grad2d=0.0002
        else:
            assert model.strategy.absgrad and model.strategy.grow_grad2d==0.0008
        if row['component']=='clone_opacity':
            import gsplat.strategy.default as default
            import gsplat.strategy.ops as ops
            previous=ops.duplicate
            def duplicate(*,params,optimizers,state,mask):
                count=corrected_duplicate(previous,params=params,optimizers=optimizers,state=state,mask=mask)
                operation_stats['clone_calls']+=1;operation_stats['clones']+=count
            ops.duplicate=duplicate; default.duplicate=duplicate
        strategy=model.strategy
        previous_post=strategy.step_post_backward
        def post(self,params,optimizers,state,step,info,**kw):
            if step==1001:
                with (out/'first_step_tensors.pt').open('xb') as handle:
                    torch.save({'parameters':{k:v.detach().cpu().clone() for k,v in params.items()},
                                'gradients':{k:None if v.grad is None else v.grad.detach().cpu().clone() for k,v in params.items()}},handle)
                w.write(out/'first_gradient.json',{
                    'means_grad':state_digest(params['means'].grad),
                    'opacity_grad':state_digest(params['opacities'].grad),
                    'params':{k:state_digest(v) for k,v in params.items()},
                    'strategy':{'absgrad':self.absgrad,'threshold':self.grow_grad2d},
                    'gpu':torch.cuda.get_device_name(),
                })
            value=previous_post(params,optimizers,state,step,info,**kw)
            if step==1100:
                for key,param in params.items():
                    if not torch.isfinite(param).all(): raise RuntimeError('nonfinite parameter '+key)
                    optimizer=optimizers[key]
                    if not any(p is param for group in optimizer.param_groups for p in group['params']):
                        raise RuntimeError('optimizer binding '+key)
                w.write(out/'operation_check.json',{
                    'step':step,'stats':dict(operation_stats),'population':len(params['means']),
                    'finite_parameters':True,'optimizer_bindings':True,
                    'absgrad':self.absgrad,'threshold':self.grow_grad2d,
                })
            return value
        strategy.step_post_backward=types.MethodType(post,strategy)
        w.write(out/'CONFIG_RECEIPT.json',{'row':row,'start':1001,'end':end,
            'common_prefix_verified':result[3],'absgrad':strategy.absgrad,
            'threshold':strategy.grow_grad2d,'clone_opacity_correction':row['component']=='clone_opacity',
            'revised_split_opacity':strategy.revised_opacity,'training_fraction':0.85,
            'warning':'Component continuation from native absgrad step1000, not full paper reproduction.'})
        return result
    w.create=create
    if a.stage in ('smoke','train'):
        w.train(task,out,end)
    if a.stage in ('smoke','eval'):
        w.evaluate(task,out,end)
        w.write(out/'FIT_RECEIPT.json',{'status':'SMOKE_COMPLETE' if a.stage=='smoke' else 'SCORED',
            'row':row,'end':end,'job_id':os.environ.get('SLURM_JOB_ID'),
            'evaluation_sha256':w.sha(out/'evaluation_summary.json')})

if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc(); raise
