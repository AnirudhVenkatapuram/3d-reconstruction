import hashlib,json,tempfile,types,unittest
from pathlib import Path
import torch
from resource_guard import LIMIT,ResourceAbort,check_population,resource_scope
from lifecycle import abort_marker_sink

TASK='U2-t02-42-0-N'
class FakeMeans:
    def __init__(self,n):self.n=n
    def __len__(self):return self.n

def modules():
    def make(delta):
        def op(*,params,optimizers,state,mask,**kwargs):params['means'].n+=delta*int(mask.sum().item())
        return op
    ops=types.SimpleNamespace(duplicate=make(1),split=make(1),remove=make(-1))
    default=types.SimpleNamespace(duplicate=ops.duplicate,split=ops.split,remove=ops.remove)
    return ops,default
class Tests(unittest.TestCase):
    def test_exact_limit_allowed_growth_above_aborts_without_mutation(self):
        ops,default=modules();p={'means':FakeMeans(LIMIT-1)};model=types.SimpleNamespace(step=2000);records=[]
        with resource_scope(ops,default,model,task_id=TASK,sink=records.append):
            mask=torch.zeros(LIMIT-1,dtype=torch.bool);mask[0]=True
            ops.duplicate(params=p,optimizers={},state={},mask=mask);self.assertEqual(len(p['means']),LIMIT)
            mask=torch.zeros(LIMIT,dtype=torch.bool);mask[0]=True
            with self.assertRaises(ResourceAbort):default.split(params=p,optimizers={},state={},mask=mask)
            self.assertEqual(len(p['means']),LIMIT);self.assertEqual(records[0]['projected'],LIMIT+1)
            self.assertFalse(records[0]['algorithmic_point_cap'])
        self.assertIs(ops.duplicate,default.duplicate)
    def test_preexisting_above_limit_and_bad_masks_fail(self):
        with self.assertRaises(ResourceAbort):check_population({'means':FakeMeans(LIMIT+1)},task_id=TASK,step=1001,sink=lambda x:None)
        ops,default=modules();p={'means':FakeMeans(3)}
        with resource_scope(ops,default,types.SimpleNamespace(step=1001),task_id=TASK,sink=lambda x:None):
            with self.assertRaises(RuntimeError):ops.duplicate(params=p,optimizers={},state={},mask=torch.tensor([1,0,0]))
            with self.assertRaises(RuntimeError):ops.duplicate(params=p,optimizers={},state={},mask=torch.tensor([True]))
            with self.assertRaises(RuntimeError):ops.duplicate(p,{}, {}, torch.tensor([True,False,False]))
    def test_remove_and_alias_nesting_restoration(self):
        ops,default=modules();orig=ops.remove;p={'means':FakeMeans(3)}
        with resource_scope(ops,default,types.SimpleNamespace(step=1001),task_id=TASK,sink=lambda x:None):
            with self.assertRaises(RuntimeError):
                with resource_scope(ops,default,types.SimpleNamespace(step=1001),task_id=TASK,sink=lambda x:None):pass
            ops.remove(params=p,optimizers={},state={},mask=torch.tensor([True,False,False]));self.assertEqual(len(p['means']),2)
        self.assertIs(ops.remove,orig);self.assertIs(default.remove,orig)
    def test_marker_no_overwrite_owner_and_actual_abort(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/TASK;p.mkdir();owner=p/'OWNER.json';owner.write_text(json.dumps({'task_id':TASK}));owner_sha=hashlib.sha256(owner.read_bytes()).hexdigest()
            sink=abort_marker_sink(p,task_id=TASK,owner_sha256=owner_sha,slurm_id='123_4')
            with self.assertRaises(ResourceAbort):check_population({'means':FakeMeans(LIMIT+1)},task_id=TASK,step=2,sink=sink)
            marker=json.loads((p/'RESOURCE_ABORT.json').read_text());self.assertEqual(marker['slurm_id'],'123_4');self.assertTrue(marker['requires_sacct_reconciliation'])
            with self.assertRaises(FileExistsError):check_population({'means':FakeMeans(LIMIT+1)},task_id=TASK,step=2,sink=sink)
            with self.assertRaises(RuntimeError):abort_marker_sink(p,task_id=TASK,owner_sha256='0'*64,slurm_id='123_4')

class ActualGsplatTests(unittest.TestCase):
    def test_real_gsplat_default_aliases_and_duplicate(self):
        import gsplat.strategy.ops as ops
        import gsplat.strategy.default as default
        m=types.SimpleNamespace(step=1001);param=torch.nn.Parameter(torch.arange(9,dtype=torch.float32).reshape(3,3))
        params={'means':param};optimizers={'means':torch.optim.Adam([param],lr=.01)};state={'lineage':torch.arange(3)}
        original=ops.duplicate
        with resource_scope(ops,default,m,task_id=TASK,sink=lambda x:None):
            default.duplicate(params=params,optimizers=optimizers,state=state,mask=torch.tensor([True,False,False]))
            self.assertEqual(len(params['means']),4);self.assertEqual(state['lineage'].tolist(),[0,1,2,0]);self.assertIs(optimizers['means'].param_groups[0]['params'][0],params['means'])
        self.assertIs(ops.duplicate,original);self.assertIs(default.duplicate,original)
