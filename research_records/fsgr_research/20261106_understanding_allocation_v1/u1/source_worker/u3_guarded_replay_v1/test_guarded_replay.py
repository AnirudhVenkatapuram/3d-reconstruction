import json,tempfile,types,unittest
from pathlib import Path
import numpy as np
import torch
import gsplat.strategy.default as default
import gsplat.strategy.ops as ops
import guarded_topology_replay as mod
from guard import Guard,ResourceAbort,LIMIT
from replay_scope import replay_scope,launch,sha

TASK='U3a-t02-s42-Z-off-r0'
def duplicate_fake(*,params,optimizers,state,mask):params['means']=torch.cat([params['means'],params['means'][mask]])
class Tests(unittest.TestCase):
    def test_direct_tape_replay_preserves_mask_and_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m=types.SimpleNamespace(step=1100,gauss_params={'means':torch.tensor([1.,2.])});g=Guard(m,TASK,lambda r:None)
            record=mod.TopologyTape(root/'record',operation_guard=g);record.begin(1100,'grow',2)
            record.operation('duplicate',duplicate_fake,params=m.gauss_params,optimizers={},state={},mask=torch.tensor([True,False]));record.end((1,0),3);record.finish()
            m.gauss_params={'means':torch.tensor([1.,2.])};replay=mod.TopologyTape(root/'replay',root/'record',operation_guard=g);replay.begin(1100,'grow',2)
            replay.operation('duplicate',duplicate_fake,params=m.gauss_params,optimizers={},state={},mask=torch.tensor([False,True]));replay.end((1,0),3);replay.finish()
            self.assertEqual(m.gauss_params['means'].tolist(),[1.,2.,1.])
            with self.assertRaises(RuntimeError):replay.operation('duplicate',duplicate_fake,params=m.gauss_params,optimizers={},state={},mask=torch.tensor([False]*3))
    def test_direct_replayed_mask_over_cap_aborts_before_captured_function(self):
        class Big:
            device=torch.device('cpu')
            def __len__(self):return LIMIT
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ref=root/'ref';ref.mkdir();bits=np.zeros(LIMIT,dtype=np.uint8);bits[0]=1;p=ref/'mask.npy';np.save(p,np.packbits(bits),allow_pickle=False)
            rng=mod.rng_signature();ev=dict(operation='duplicate',before=LIMIT,after=LIMIT+1,selected=1,mask_length=LIMIT,rng_before=rng,rng_after=rng,mask_file='mask.npy',mask_sha256=sha(p))
            (ref/'manifest.json').write_text(json.dumps(dict(mode='adaptive_record',exact_event_count_rng_checks=True,phases=[dict(step=1100,phase='grow',before=LIMIT,after=LIMIT+1,result=[1,0],operations=[ev])],total_operations=1)))
            m=types.SimpleNamespace(step=1100,gauss_params={'means':Big()});records=[];g=Guard(m,TASK,records.append);t=mod.TopologyTape(root/'out',ref,operation_guard=g);t.begin(1100,'grow',LIMIT)
            called=[]
            with self.assertRaises(ResourceAbort):t.operation('duplicate',lambda **kw:called.append(True),params=m.gauss_params,optimizers={},state={},mask=torch.zeros(LIMIT,dtype=torch.bool))
            self.assertEqual(called,[]);self.assertEqual(records[0]['selected'],1);self.assertEqual(records[0]['projected'],LIMIT+1)
    def test_actual_strategy_replay_direct_wrapper_and_restoration(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);strat=default.DefaultStrategy(grow_grad2d=1.,grow_scale3d=.1,refine_scale2d_stop_iter=0)
            def make():
                vals={'means':torch.zeros(2,3),'scales':torch.zeros(2,3),'quats':torch.tensor([[1.,0.,0.,0.]]*2),'opacities':torch.zeros(2,1)}
                params={k:torch.nn.Parameter(v) for k,v in vals.items()};return params,{k:torch.optim.Adam([p],lr=.001) for k,p in params.items()}
            params,opt=make();m=types.SimpleNamespace(step=1100,strategy=strat,gauss_params=params);g=Guard(m,TASK,lambda r:None)
            t=mod.TopologyTape(root/'ref',operation_guard=g);t.begin(1100,'grow',2)
            t.operation('duplicate',ops.duplicate,params=params,optimizers=opt,state={},mask=torch.tensor([True,False]));t.end((1,0),3);t.finish()
            params,opt=make();m.gauss_params=params;state={'grad2d':torch.tensor([0.,0.]),'count':torch.ones(2),'scene_scale':1.};original=ops.duplicate
            donor=root/'donor.json';donor.write_text(json.dumps(dict(task_id='U2-t02-42-0-Z',status='COMPLETE_VALID',tape_manifest_sha256=sha(root/'ref/manifest.json'))))
            wrong=root/'wrong.json';wrong.write_text(json.dumps(dict(task_id='U2-t02-42-0-A',status='COMPLETE_VALID',tape_manifest_sha256=sha(root/'ref/manifest.json'))))
            with self.assertRaises(RuntimeError):
                with replay_scope(m,task_id=TASK,reference_dir=root/'ref',expected_reference_sha=sha(root/'ref/manifest.json'),donor_receipt_path=wrong,expected_donor_receipt_sha=sha(wrong),expected_snapshot_sha=sha(Path(__file__).parent/'SOURCE_PIN.json'),output_dir=root/'bad',expected_strategy_class=type(strat),abort_sink=lambda r:None):pass
            self.assertFalse((root/'bad').exists())
            with replay_scope(m,task_id=TASK,reference_dir=root/'ref',expected_reference_sha=sha(root/'ref/manifest.json'),donor_receipt_path=donor,expected_donor_receipt_sha=sha(donor),expected_snapshot_sha=sha(Path(__file__).parent/'SOURCE_PIN.json'),output_dir=root/'out',expected_strategy_class=type(strat),abort_sink=lambda r:None) as tape:
                self.assertEqual(strat._grow_gs(params,opt,state,1100),(1,0));tape.finish()
            self.assertEqual(len(params['means']),3);self.assertIs(ops.duplicate,original);self.assertIs(default.duplicate,original)
    def test_mandatory_guard_and_launch_stop(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TypeError):mod.TopologyTape(Path(d)/'x')
            with self.assertRaises(RuntimeError):mod.TopologyTape(Path(d)/'y',operation_guard=types.SimpleNamespace(before=lambda *x:0,after=lambda *x:None))
        with self.assertRaises(RuntimeError):launch()
