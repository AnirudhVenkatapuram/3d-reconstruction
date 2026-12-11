"""Exact allocation-history recording/replay for a causal diagnostic, not a method."""
from pathlib import Path
import hashlib,json,pickle,random
import numpy as np
import torch
from guard import Guard


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rng_signature():
    result=dict(torch_cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        python=hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
        numpy=hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest())
    if torch.cuda.is_available():result['torch_cuda']=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
    return result


class TopologyTape:
    """Checks event, shape and RNG parity while prescribing the recorded masks."""
    def __init__(self,output,reference=None,*,operation_guard):
        if type(operation_guard) is not Guard:raise RuntimeError('mandatory exact typed resource guard missing')
        self.operation_guard=operation_guard
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.reference=Path(reference) if reference else None
        self.replay=self.reference is not None;self.phases=[];self.current=None;self.phase_index=0
        self.operation_index=0;self.total_operations=0;self.shadow=[]
        self.recorded=json.loads((self.reference/'manifest.json').read_text()) if self.replay else None
        if self.replay:
            for phase in self.recorded['phases']:
                for event in phase['operations']:
                    if file_sha(self.reference/event['mask_file'])!=event['mask_sha256']:raise RuntimeError('Tape mask changed')

    def begin(self,step,name,count,shadow=None):
        if self.current is not None:raise RuntimeError('Nested topology phase')
        self.current=dict(step=int(step),phase=name,before=int(count),operations=[])
        self.operation_index=0;self.shadow=shadow or {}
        if self.replay:
            if self.phase_index>=len(self.recorded['phases']):raise RuntimeError('Extra replay phase')
            expected=self.recorded['phases'][self.phase_index]
            if (expected['step'],expected['phase'],expected['before'])!=(int(step),name,int(count)):
                raise RuntimeError('Replay step/phase/population mismatch')
        return self.recorded['phases'][self.phase_index]['operations'] if self.replay else None

    def mask(self,event,device):
        packed=np.load(self.reference/event['mask_file'],allow_pickle=False)
        values=np.unpackbits(packed,count=event['mask_length']).astype(np.bool_)
        return torch.from_numpy(values).to(device=device)

    def operation(self,name,function,*,params,optimizers,state,mask,**kwargs):
        if self.current is None:raise RuntimeError('topology operation outside recorded guarded phase')
        before=len(params['means']);rng_before=rng_signature();expected=None
        if mask.ndim!=1 or mask.dtype!=torch.bool or len(mask)!=before:raise RuntimeError('Invalid operation mask shape/type')
        if self.replay:
            ops=self.recorded['phases'][self.phase_index]['operations']
            if self.operation_index>=len(ops):raise RuntimeError('Extra replay operation')
            expected=ops[self.operation_index]
            if expected['operation']!=name or expected['before']!=before:raise RuntimeError('Replay operation/population mismatch')
            mask=self.mask(expected,params['means'].device)
            if len(mask)!=before:raise RuntimeError('Recorded mask length does not match population')
            if rng_before!=expected['rng_before']:raise RuntimeError('Replay RNG differs before operation')
        values=mask.detach().cpu().numpy();selected=int(values.sum())
        if self.replay and selected!=expected['selected']:raise RuntimeError('Replay selected count differs')
        shadow=self.shadow.get(name)
        mismatch=int(np.count_nonzero(values[:len(shadow)]!=shadow)) if shadow is not None else None
        if not self.replay and mismatch not in [None,0]:raise RuntimeError('Shadow/native selection implementation mismatch')
        expected_after=self.operation_guard.before(name,params,mask,self.current['step'])
        result=function(params=params,optimizers=optimizers,state=state,mask=mask,**kwargs)
        self.operation_guard.after(name,params,expected_after,self.current['step'])
        after=len(params['means']);rng_after=rng_signature()
        event=dict(operation=name,before=before,after=after,selected=selected,mask_length=len(values),
            rng_before=rng_before,rng_after=rng_after,native_shadow_mask_difference=mismatch)
        if self.replay:
            if after!=expected['after'] or rng_after!=expected['rng_after']:raise RuntimeError('Replay count or split RNG differs after operation')
            event.update(mask_file=expected['mask_file'],mask_sha256=expected['mask_sha256'])
        else:
            filename=f'mask_{self.total_operations:05d}.npy';np.save(self.output/filename,np.packbits(values),allow_pickle=False)
            event.update(mask_file=filename,mask_sha256=file_sha(self.output/filename))
        self.current['operations'].append(event);self.operation_index+=1;self.total_operations+=1
        return result

    def end(self,result,count):
        if self.current is None:raise RuntimeError('Missing phase')
        result=list(result) if isinstance(result,tuple) else int(result)
        self.current.update(result=result,after=int(count))
        if self.replay:
            expected=self.recorded['phases'][self.phase_index]
            if self.operation_index!=len(expected['operations']):raise RuntimeError('Missing replay operations')
            if result!=expected['result'] or int(count)!=expected['after']:raise RuntimeError('Replay phase result/count differs')
        self.phases.append(self.current);self.current=None;self.phase_index+=1

    def finish(self):
        if self.current is not None:raise RuntimeError('Unclosed topology phase')
        if self.replay and self.phase_index!=len(self.recorded['phases']):raise RuntimeError('Missing replay phases')
        result=dict(mode='replay' if self.replay else 'adaptive_record',reference=str(self.reference) if self.reference else None,
            reference_sha256=file_sha(self.reference/'manifest.json') if self.replay else None,
            phases=self.phases,total_operations=self.total_operations,exact_event_count_rng_checks=True)
        (self.output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
        return result


@torch.no_grad()
def native_shadow(strategy,params,state,step,phase):
    """Mirror installed native DefaultStrategy eligibility without mutating state."""
    if phase=='grow':
        grads=state['grad2d']/state['count'].clamp_min(1)
        small=torch.exp(params['scales']).max(dim=-1).values<=strategy.grow_scale3d*state['scene_scale']
        duplicate=(grads>strategy.grow_grad2d)&small
        split=(grads>strategy.grow_grad2d)&~small
        if step<strategy.refine_scale2d_stop_iter:split|=state['radii']>strategy.grow_scale2d
        return dict(duplicate=duplicate.cpu().numpy(),split=split.cpu().numpy())
    prune=torch.sigmoid(params['opacities'].flatten())<strategy.prune_opa
    if step>strategy.reset_every:
        big=torch.exp(params['scales']).max(dim=-1).values>strategy.prune_scale3d*state['scene_scale']
        if step<strategy.refine_scale2d_stop_iter:big|=state['radii']>strategy.prune_scale2d
        prune|=big
    return dict(remove=prune.cpu().numpy())


def install_topology_tape(model,output,reference=None,*,operation_guard):
    import types
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    tape=TopologyTape(output,reference,operation_guard=operation_guard)
    wrapped={}
    for name in ['duplicate','split','remove']:
        original=getattr(ops,name)
        def operation(*args,_name=name,_original=original,**kwargs):
            if args:raise RuntimeError('Expected named native operation arguments')
            return tape.operation(_name,_original,**kwargs)
        wrapped[name]=operation;setattr(ops,name,operation);setattr(default,name,operation)
    for method,phase in [('_grow_gs','grow'),('_prune_gs','prune')]:
        original=getattr(model.strategy,method)
        def call(strategy,params,optimizers,state,step,_phase=phase,_original=original):
            with torch.no_grad():
                shadow=native_shadow(strategy,params,state,step,_phase)
                operations=tape.begin(step,_phase,len(params['means']),shadow)
                if not tape.replay:result=_original(params,optimizers,state,step)
                else:
                    for event in operations:
                        kwargs=dict(params=params,optimizers=optimizers,state=state,
                            mask=tape.mask(event,params['means'].device))
                        if event['operation']=='split':kwargs['revised_opacity']=strategy.revised_opacity
                        wrapped[event['operation']](**kwargs)
                    value=tape.recorded['phases'][tape.phase_index]['result']
                    result=tuple(value) if _phase=='grow' else int(value)
                tape.end(result,len(params['means']))
                return result
        setattr(model.strategy,method,types.MethodType(call,model.strategy))
    return tape
