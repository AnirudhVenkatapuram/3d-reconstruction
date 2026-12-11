import json,sys,tempfile,types,unittest
from pathlib import Path
import torch
import gsplat.strategy.ops as ops
import gsplat.strategy.default as default
sys.path.insert(0,'/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
from fsgr.feature_steered_strategy import make_feature_steered_strategy
from composition import record_donor_with_guard,launch
from resource_guard import ResourceAbort,LIMIT

def case(guided):
    values={'means':torch.arange(9,dtype=torch.float32).reshape(3,3),'scales':torch.log(torch.tensor([[.05,.05,.05],[.2,.2,.2],[.05,.05,.05]])),
            'quats':torch.tensor([[1.,0.,0.,0.]]*3),'opacities':torch.zeros(3,1)}
    params={k:torch.nn.Parameter(v) for k,v in values.items()};opts={k:torch.optim.Adam([p],lr=.001) for k,p in params.items()}
    knobs=dict(grow_grad2d=1.,grow_scale3d=.1,refine_scale2d_stop_iter=0,prune_opa=.01,reset_every=3000)
    strategy=make_feature_steered_strategy(**knobs,saliency_lambda=.25,max_gaussians=0) if guided else default.DefaultStrategy(**knobs)
    state={'grad2d':torch.tensor([.9,.9,.1] if guided else [1.1,.9,.1]),'count':torch.ones(3),'scene_scale':1.}
    if guided:state.update(saliency_sum=torch.tensor([1.,1.,0.]),saliency_count=torch.ones(3))
    return types.SimpleNamespace(strategy=strategy,gauss_params=params,step=1100),opts,state
class Tests(unittest.TestCase):
    def test_actual_z_and_guided_a_recording_and_restoration(self):
        for guided,arm in [(False,'Z'),(True,'A')]:
            with self.subTest(arm=arm),tempfile.TemporaryDirectory() as d:
                model,opts,state=case(guided);s=model.strategy;orig=ops.duplicate;had='_grow_gs' in vars(s)
                with record_donor_with_guard(model,task_id=f'U2-t02-42-0-{arm}',donor_tape_dir=Path(d)/'tape',expected_strategy_class=type(s),abort_sink=lambda r:None) as tape:
                    result=s._grow_gs(model.gauss_params,opts,state,1100)
                    self.assertEqual(result,(1,1) if guided else (1,0))
                    s._prune_gs(model.gauss_params,opts,state,1100);tape.finish()
                self.assertIs(ops.duplicate,orig);self.assertIs(default.duplicate,orig);self.assertEqual('_grow_gs' in vars(s),had)
                manifest=json.loads((Path(d)/'tape/manifest.json').read_text());self.assertEqual(manifest['mode'],'adaptive_record')
                self.assertEqual(manifest['phases'][0]['operations'][0]['native_shadow_mask_difference'],0)
    def test_tampered_guided_mask_rejected_and_aliases_restored(self):
        with tempfile.TemporaryDirectory() as d:
            model,opts,state=case(True);s=model.strategy;orig=ops.duplicate
            def bad(strategy,params,optimizers,state,step):
                ops.duplicate(params=params,optimizers=optimizers,state=state,mask=torch.tensor([False,True,False]));return (1,0)
            s._grow_gs=types.MethodType(bad,s);old=s._grow_gs
            with self.assertRaises(RuntimeError):
                with record_donor_with_guard(model,task_id='U2-t02-42-0-A',donor_tape_dir=Path(d)/'tape',expected_strategy_class=type(s),abort_sink=lambda r:None):
                    s._grow_gs(model.gauss_params,opts,state,1100)
            self.assertIs(ops.duplicate,orig);self.assertIs(s._grow_gs,old)
            self.assertFalse((Path(d)/'tape/manifest.json').exists())
    def test_cap_abort_outermost_and_no_record_or_mutation(self):
        class Strategy:
            def _grow_gs(self,*args):pass
            def _prune_gs(self,*args):pass
        class Means:
            def __len__(self):return LIMIT
        with tempfile.TemporaryDirectory() as d:
            s=Strategy();model=types.SimpleNamespace(strategy=s,gauss_params={'means':Means()},step=1100);events=[];orig=ops.duplicate
            with self.assertRaises(ResourceAbort):
                with record_donor_with_guard(model,task_id='U2-t02-42-0-Z',donor_tape_dir=Path(d)/'tape',expected_strategy_class=Strategy,abort_sink=events.append):
                    mask=torch.zeros(LIMIT,dtype=torch.bool);mask[0]=True
                    ops.duplicate(params=model.gauss_params,optimizers={},state={},mask=mask)
            self.assertIs(ops.duplicate,orig);self.assertEqual(events[0]['projected'],LIMIT+1)
            self.assertFalse((Path(d)/'tape/manifest.json').exists())
    def test_empty_or_incomplete_tape_fails_and_restores(self):
        with tempfile.TemporaryDirectory() as d:
            model,opts,state=case(False);orig=ops.duplicate
            with self.assertRaises(RuntimeError):
                with record_donor_with_guard(model,task_id='U2-t02-42-0-Z',donor_tape_dir=Path(d)/'tape',expected_strategy_class=type(model.strategy),abort_sink=lambda r:None) as tape:tape.finish()
            self.assertIs(ops.duplicate,orig)
    def test_refuse_nonrepeat0_or_non_donor_and_launch(self):
        model,_,_=case(False)
        for id in ('U2-t02-42-1-Z','U2-t02-42-0-F'):
            with self.assertRaises(ValueError):
                with record_donor_with_guard(model,task_id=id,donor_tape_dir='/tmp/should-not-create-u2',expected_strategy_class=type(model.strategy),abort_sink=lambda r:None):pass
        with self.assertRaises(RuntimeError):launch()
