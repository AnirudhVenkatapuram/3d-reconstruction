import hashlib,json,sys,tempfile,types,unittest
from pathlib import Path
import torch
import gsplat.strategy.ops as ops
import gsplat.strategy.default as default
sys.path.insert(0,'/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
from fsgr.feature_steered_strategy import make_feature_steered_strategy
from integrated_driver import PausedCandidate,verify_snapshot,guarded_recording,launch
from worker_skeleton import NotReleased

ROOT=Path(__file__).resolve().parent
class FakeTrainer:
    def train_iteration(self,step):raise NotReleased('paused')
FakeTrainer.train_iteration.__u2_guard__='hard-stop-v1'

def case(arm,root):
    task=f'U2-t02-42-0-{arm}';out=Path(root)/task;out.mkdir();owner=out/'OWNER.json';owner.write_text(json.dumps({'task_id':task}))
    owner_sha=hashlib.sha256(owner.read_bytes()).hexdigest()
    knobs=dict(grow_grad2d=1.,grow_scale3d=.1,refine_scale2d_stop_iter=0,prune_opa=.01,reset_every=3000)
    guided=arm=='A';strategy=make_feature_steered_strategy(**knobs,saliency_lambda=.25,max_gaussians=0) if guided else default.DefaultStrategy(**knobs)
    vals={'means':torch.arange(9,dtype=torch.float32).reshape(3,3),'scales':torch.log(torch.tensor([[.05,.05,.05],[.2,.2,.2],[.05,.05,.05]])),
          'quats':torch.tensor([[1.,0.,0.,0.]]*3),'opacities':torch.zeros(3,1)}
    params={k:torch.nn.Parameter(v) for k,v in vals.items()};opts={k:torch.optim.Adam([p],lr=.001) for k,p in params.items()}
    state={'grad2d':torch.tensor([.9,.9,.1] if guided else [1.1,.9,.1]),'count':torch.ones(3),'scene_scale':1.}
    if guided:state.update(saliency_sum=torch.tensor([1.,1.,0.]),saliency_count=torch.ones(3))
    model=types.SimpleNamespace(strategy=strategy,gauss_params=params,step=1100)
    trainer=FakeTrainer();trainer.pipeline=types.SimpleNamespace(model=model);trainer._u2_restored_receipt=dict(component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True)
    if arm=='A':trainer._u2_map_receipt={'installed':True}
    if arm=='F':trainer._u2_teacher_guard_receipt={'installed':True};trainer._u2_adapter=types.SimpleNamespace(installed=True)
    row=dict(task_id=task,capture='t02',seed=42,repeat=0,arm=arm,output_dir=str(out))
    sh=hashlib.sha256((ROOT/'SOURCE_PIN.json').read_bytes()).hexdigest()
    c=PausedCandidate(row,None,FakeTrainer,{'execution':'HARD_BLOCKED'},ROOT,sh)
    return c,trainer,opts,state,out,owner_sha

class Tests(unittest.TestCase):
    def test_snapshot_pin_and_launch_hard_stop(self):
        sha=hashlib.sha256((ROOT/'SOURCE_PIN.json').read_bytes()).hexdigest();verify_snapshot(ROOT,sha)
        with self.assertRaises(RuntimeError):verify_snapshot(ROOT,'0'*64)
        with self.assertRaises(NotReleased):launch()
    def test_real_strategy_donor_scope_z_and_a(self):
        for arm in ('Z','A'):
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as d:
                c,t,opt,state,out,owner=case(arm,d);s=t.pipeline.model.strategy;orig=ops.duplicate
                with guarded_recording(c,t,task_dir=out,owner_sha256=owner,slurm_id='123_0') as h:
                    self.assertTrue(h['donor']);self.assertEqual(h['pre_step_check'](),3)
                    s._grow_gs(t.pipeline.model.gauss_params,opt,state,1100);s._prune_gs(t.pipeline.model.gauss_params,opt,state,1100);h['tape'].finish()
                self.assertIs(ops.duplicate,orig);self.assertTrue((out/'donor_tape/manifest.json').exists())
                with self.assertRaises(NotReleased):t.train_iteration(1100)
    def test_feature_nondonor_requires_teacher_and_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            c,t,opt,state,out,owner=case('F',d);del t._u2_teacher_guard_receipt
            with self.assertRaises(RuntimeError):
                with guarded_recording(c,t,task_dir=out,owner_sha256=owner,slurm_id='123_0'):pass
            t._u2_teacher_guard_receipt={'ok':True}
            with guarded_recording(c,t,task_dir=out,owner_sha256=owner,slurm_id='123_0') as h:
                self.assertFalse(h['donor']);self.assertIsNone(h['tape'])
            self.assertFalse((out/'donor_tape').exists())
