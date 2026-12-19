"""Within-process conditional event comparison; never a quality result."""
import copy
import torch
from lineage_witness import LineageRefused,Witness

_TOKEN=object()
class _Captured:
    __slots__=('token','row','before','masks')
    def __init__(self,token,row,before,masks):
        if token is not _TOKEN:raise LineageRefused('internal event capture required')
        self.token=token;self.row=copy.deepcopy(row);self.before=copy.deepcopy(before)
        self.masks={k:v.detach().cpu().clone() for k,v in masks.items()}

def capture_internal(witness,row,before,masks):
    """Called only by the bounded loop, after source and event checks."""
    if type(witness) is not Witness or not witness._active or witness._captured_event is not before:
        raise LineageRefused('live internally captured event required')
    if row.get('arm') not in ('A','T') or before.get('observed_prior_operations')!=0 or before.get('boundary_count')!=301:
        raise LineageRefused('unverified pre-event observation coverage')
    if not isinstance(masks,dict) or set(masks)!={'clone','split'}:raise LineageRefused('typed masks missing')
    if any(not isinstance(v,torch.Tensor) or v.dtype!=torch.bool or v.ndim!=1 for v in masks.values()):raise LineageRefused('invalid mask')
    return _Captured(_TOKEN,row,before,masks)

def compare(a,t):
    if type(a) is not _Captured or type(t) is not _Captured or a.token is not _TOKEN or t.token is not _TOKEN:
        raise LineageRefused('untrusted external evidence')
    if a.row.get('arm')!='A' or t.row.get('arm')!='T':raise LineageRefused('A then T required')
    if any(a.row.get(k)!=t.row.get(k) or a.row.get(k) is None for k in ('capture','seed','repeat')):
        raise LineageRefused('task identity mismatch')
    keys=('prefix','source_sha256','lineage_sha256','field_sha256','rng_sha256','camera_queue_sha256','camera_sampler_sha256','train_cameras_sha256','non_saliency_adc_sha256','strategy_settings_sha256')
    if any(k not in a.before or k not in t.before or a.before[k]!=t.before[k] for k in keys):
        raise LineageRefused('pre-event lineage or state mismatch: inconclusive')
    components=('optimizers','schedulers','scaler')
    ac=a.before.get('all_components');tc=t.before.get('all_components')
    if not isinstance(ac,dict) or not isinstance(tc,dict) or any(k not in ac or k not in tc or ac[k]!=tc[k] for k in components):
        raise LineageRefused('optimizer/scheduler/scaler mismatch: inconclusive')
    difference={}
    for kind in ('clone','split'):
        x,y=a.masks[kind],t.masks[kind]
        if x.shape!=y.shape:raise LineageRefused('parent mask shape mismatch')
        difference[kind]=int(torch.logical_xor(x,y).sum())
    if sum(difference.values())==0:raise LineageRefused('no typed selection difference: inconclusive')
    return {'status':'CONDITIONAL_SELECTION_DIFFERENCE','typed_xor':difference,'quality_result':False}
