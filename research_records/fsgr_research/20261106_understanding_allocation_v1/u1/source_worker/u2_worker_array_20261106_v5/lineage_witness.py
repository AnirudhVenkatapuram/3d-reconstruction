"""Candidate observed lineage tracker, no cross-branch comparison authorization."""
import hashlib,json
from contextlib import contextmanager
import torch
from composition import sha,OPS_SHA,DEFAULT_SHA
from source_coverage import check_strategy

class LineageRefused(RuntimeError):pass

def _hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def _pin(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

class Witness:
    def __init__(self,model,restore_receipt,source_sha):
        keys=('checkpoint_sha256','sidecar_sha256','metadata_sha256')
        if not isinstance(restore_receipt,dict) or any(not _pin(restore_receipt.get(k)) for k in keys) or not _pin(source_sha):raise LineageRefused('prefix/source identity unavailable')
        if any(restore_receipt.get(k) is not True for k in ('component_digests_verified','first_rgb_verified','first_photo_loss_verified')):raise LineageRefused('restored state unverified')
        self.prefix={k:restore_receipt[k] for k in keys};self.source_sha=source_sha;self.model=model
        n=int(model.gauss_params['means'].shape[0]);self.ids=[_hash(['root',self.prefix,i]) for i in range(n)]
        self.sequence=[];self.boundary_count=0;self._active=False;self._captured_event=None;self._objects=self._param_objects()
    def _param_objects(self):
        params=self.model.gauss_params
        if not isinstance(params,(dict,torch.nn.ParameterDict)) or not params:raise LineageRefused('missing parameter inventory')
        n=len(self.ids)
        if any(not isinstance(x,torch.Tensor) or x.ndim<1 or x.shape[0]!=n for x in params.values()):raise LineageRefused('parameter population mismatch')
        return tuple((name,id(value)) for name,value in sorted(params.items()))
    def boundary(self):
        if self._param_objects()!=self._objects:raise LineageRefused('unobserved parameter replacement')
    def record(self,kind,mask,before,after):
        if kind not in ('duplicate','split','remove') or not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.ndim!=1 or len(mask)!=len(self.ids) or before!=len(self.ids):raise LineageRefused('invalid lineage operation')
        selected=[i for i,v in enumerate(mask.tolist()) if v];remaining=[i for i,v in enumerate(mask.tolist()) if not v];old=self.ids;ordinal=len(self.sequence)
        if kind=='duplicate':new=old+[_hash(['duplicate',old[i],ordinal]) for i in selected]
        elif kind=='split':new=[old[i] for i in remaining]+[_hash(['split',old[i],ordinal,j]) for j in (0,1) for i in selected]
        else:new=[old[i] for i in remaining]
        if len(new)!=after or len(set(new))!=len(new):raise LineageRefused('operation population or identity mismatch')
        self.ids=new;self.sequence.append({'kind':kind,'selected':len(selected),'before':before,'after':after,'mask_sha256':_hash(mask.tolist())});self._objects=self._param_objects()
    def pre_event(self,primitive):
        self.boundary();components=primitive.component_digests(self.model_trainer)
        keys=('pipeline','optimizers','schedulers','scaler','strategy','camera_queue','camera_sampler','train_cameras','rng')
        if not isinstance(components,dict) or set(components)!=set(keys) or any(not _pin(components[k]) for k in keys):raise LineageRefused('incomplete pre-event state')
        state=self.model.strategy_state
        if not isinstance(state,dict):raise LineageRefused('strategy state missing')
        non_saliency={k:v for k,v in state.items() if k not in ('saliency_sum','saliency_count')}
        non_saliency_sha=primitive.state_digest(non_saliency)
        strategy=self.model.strategy
        names=('refine_start_iter','refine_stop_iter','refine_every','reset_every','pause_refine_after_reset','grow_grad2d','grow_scale3d','grow_scale2d','refine_scale2d_stop_iter','prune_opa','prune_scale3d','prune_scale2d','absgrad','key_for_gradient','revised_opacity')
        settings={k:getattr(strategy,k,None) for k in names}
        if any(v is None or type(v) not in (int,float,bool,str) for v in settings.values()):raise LineageRefused('incomplete strategy settings')
        settings_sha=primitive.state_digest(settings)
        if not _pin(settings_sha):raise LineageRefused('invalid strategy settings digest')
        if not _pin(non_saliency_sha):raise LineageRefused('invalid non-saliency digest')
        receipt={'strategy_settings_sha256':settings_sha,'non_saliency_adc_sha256':non_saliency_sha,'observed_prior_operations':len(self.sequence),'boundary_count':self.boundary_count,'lineage_sha256':_hash(self.ids),'prefix':dict(self.prefix),'source_sha256':self.source_sha,
                'field_sha256':components['pipeline'],'rng_sha256':components['rng'],
                'camera_queue_sha256':components['camera_queue'],'camera_sampler_sha256':components['camera_sampler'],
                'train_cameras_sha256':components['train_cameras'],'all_components':components}
        self._captured_event=receipt
        return receipt

@contextmanager
def lineage_scope(trainer,source_sha):
    import gsplat.strategy.ops as ops
    import gsplat.strategy.default as default
    if sha(ops.__file__)!=OPS_SHA or sha(default.__file__)!=DEFAULT_SHA:raise LineageRefused('gsplat source mismatch')
    check_strategy(trainer.pipeline.model.strategy)
    witness=Witness(trainer.pipeline.model,getattr(trainer,'_u2_restored_receipt',None),source_sha);witness.model_trainer=trainer
    originals={}
    for name in ('duplicate','split','remove'):
        a=getattr(ops,name);b=getattr(default,name)
        if a is not b:raise LineageRefused('operation alias mismatch')
        originals[name]=a
    def wrap(name):
        def call(*args,**kwargs):
            original_boundary()
            if args or kwargs.get('params') is not witness.model.gauss_params:raise LineageRefused('unrecognized operation call')
            mask=kwargs.get('mask')
            if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.ndim!=1:raise LineageRefused('bad operation mask')
            before=len(witness.ids);saved=mask.detach().cpu().clone()
            result=originals[name](*args,**kwargs)
            if not torch.equal(mask.detach().cpu(),saved):raise LineageRefused('operation mutated input mask')
            after=int(witness.model.gauss_params['means'].shape[0]);witness.record(name,saved,before,after)
            return result
        return call
    wrappers={n:wrap(n) for n in originals}
    for n,w in wrappers.items():setattr(ops,n,w);setattr(default,n,w)
    original_boundary=witness.boundary
    allowed=[wrappers]
    def checked_boundary():
        current=allowed[0]
        if any(getattr(ops,n) is not current.get(n,wrappers[n]) or getattr(default,n) is not current.get(n,wrappers[n]) for n in wrappers):
            raise LineageRefused('topology operation alias replaced')
        original_boundary()
        witness.boundary_count+=1
    @contextmanager
    def observation_scope(observation):
        previous=observation.get('_previous_aliases');outer=observation.get('_observer_aliases')
        if not isinstance(previous,dict) or not isinstance(outer,dict) or set(previous)!={'duplicate','split'} or set(outer)!=set(previous):
            raise LineageRefused('invalid observer scope')
        if any(previous[n] is not wrappers[n] or getattr(ops,n) is not outer[n] or getattr(default,n) is not outer[n] for n in previous):
            raise LineageRefused('observer not nested over lineage wrappers')
        allowed[0]=dict(wrappers,**outer)
        try:yield
        finally:allowed[0]=wrappers
    witness.boundary=checked_boundary
    witness.observation_scope=observation_scope
    witness._active=True
    try:yield witness
    finally:
        witness._active=False
        intact=all(getattr(ops,n) is wrappers[n] and getattr(default,n) is wrappers[n] for n in wrappers)
        for n,v in originals.items():setattr(ops,n,v);setattr(default,n,v)
        if not intact:raise LineageRefused('lineage wrappers changed')

def compare_event_lineage(*args,**kwargs):
    raise LineageRefused('unobserved in-place reorder and live provenance remain unverified; comparison blocked')

def _compare_recorded_events(a,b,masks_a,masks_b):
    """Conditional arithmetic only; caller cannot treat it as verified provenance."""
    fields=('prefix','source_sha256','lineage_sha256','field_sha256','rng_sha256','camera_queue_sha256','camera_sampler_sha256','train_cameras_sha256')
    if not isinstance(a,dict) or not isinstance(b,dict) or any(k not in a or k not in b or a[k]!=b[k] for k in fields):
        raise LineageRefused('pre-event prefix/source/lineage/field/RNG/camera mismatch')
    if not isinstance(masks_a,dict) or not isinstance(masks_b,dict) or set(masks_a)!={'clone','split'} or set(masks_b)!={'clone','split'}:
        raise LineageRefused('typed parent masks required')
    differences={}
    for key in ('clone','split'):
        x,y=masks_a[key],masks_b[key]
        if not isinstance(x,torch.Tensor) or not isinstance(y,torch.Tensor) or x.dtype!=torch.bool or y.dtype!=torch.bool or x.ndim!=1 or x.shape!=y.shape:
            raise LineageRefused('incompatible parent masks')
        differences[key]=int(torch.logical_xor(x,y).sum())
    if sum(differences.values())==0:raise LineageRefused('no observed typed selection difference')
    return differences
