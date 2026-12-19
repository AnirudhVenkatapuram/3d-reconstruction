import types
import unittest
import torch
from state_transaction import probe_transaction,StateRefused
from integrated_driver import _require_setup

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor([1.]));self._vggt=torch.nn.Linear(1,1).eval().requires_grad_(False)
        self.info={'means2d':torch.tensor([2.],requires_grad=True)};self.step=1001;self.strategy_state={'n':1}
class Primitive:
    def state_digest(self,x):
        def plain(v):
            if isinstance(v,torch.Tensor):return v.detach().tolist()
            if isinstance(v,dict):return {k:plain(z) for k,z in v.items()}
            if isinstance(v,(list,tuple)):return [plain(z) for z in v]
            return v
        return repr(plain(x))
    def component_digests(self,t):return (self.state_digest(t.pipeline.state_dict()),self.state_digest(t.pipeline.model.strategy_state),self.state_digest(torch.get_rng_state()))
class Callback:
    def __init__(self):self.func=lambda:None
class Tests(unittest.TestCase):
    def make(self):
        model=Model();dm=types.SimpleNamespace(eval_unseen_cameras=[2])
        pipeline=torch.nn.Module();pipeline.model=model;pipeline.datamanager=dm
        trainer=types.SimpleNamespace(pipeline=pipeline,callbacks=[Callback()],step=1001,_start_step=1001)
        return trainer,types.SimpleNamespace(pending=None),Primitive()
    def test_unchanged_success_preserves_graph_and_objects(self):
        t,a,p=self.make();m=t.pipeline.model
        x=m.info['means2d'];out=(m.weight*x).sum();version=m.weight._version
        info=m.info;strategy=m.strategy_state;callbacks=t.callbacks;queue=t.pipeline.datamanager.eval_unseen_cameras
        with probe_transaction(t,a,p):
            torch.autograd.grad(out,x,retain_graph=True)
        self.assertIs(m.info,info);self.assertIs(m.strategy_state,strategy);self.assertIs(t.callbacks,callbacks);self.assertIs(t.pipeline.datamanager.eval_unseen_cameras,queue)
        self.assertEqual(version,m.weight._version);self.assertFalse(hasattr(t,'_u2_probe_discarded'))
        out.backward();self.assertEqual(m.weight.grad.item(),2.)
    def test_mutation_discards_instead_of_restoring(self):
        t,a,p=self.make();m=t.pipeline.model
        with self.assertRaisesRegex(StateRefused,'mutated'):
            with probe_transaction(t,a,p):
                with torch.no_grad():m.weight.add_(2)
        self.assertEqual(m.weight.item(),3.);self.assertTrue(t._u2_probe_discarded)
        with self.assertRaises(StateRefused):
            with probe_transaction(t,a,p):pass
        with self.assertRaisesRegex(RuntimeError,'discarded'):_require_setup(types.SimpleNamespace(),t)
    def test_exception_is_preserved_and_task_discarded(self):
        t,a,p=self.make()
        with self.assertRaisesRegex(ValueError,'probe failure'):
            with probe_transaction(t,a,p):raise ValueError('probe failure')
        self.assertTrue(t._u2_probe_discarded)
    def test_unknown_and_alias_fail_closed(self):
        for invalid in ('alias','object'):
            t,a,p=self.make();m=t.pipeline.model
            m.info['extra']=m.info['means2d'].view(-1) if invalid=='alias' else object()
            with self.assertRaises(StateRefused):
                with probe_transaction(t,a,p):pass
            self.assertTrue(t._u2_probe_discarded)

if __name__=='__main__':unittest.main()
