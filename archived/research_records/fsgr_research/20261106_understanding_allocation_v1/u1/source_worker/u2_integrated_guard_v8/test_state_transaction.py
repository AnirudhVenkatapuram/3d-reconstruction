import copy
import types
import unittest
import torch
from state_transaction import probe_transaction,StateRefused

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor([1.]));self.info={'means2d':torch.tensor([2.],requires_grad=True)};self.step=1001
class Primitive:
    def state_digest(self,x):
        def plain(v):
            if isinstance(v,torch.Tensor):return v.detach().tolist()
            if isinstance(v,dict):return {k:plain(z) for k,z in v.items()}
            if isinstance(v,(list,tuple)):return [plain(z) for z in v]
            return v
        return repr(plain(x))
    def capture_sidecar(self,t):return {'rng':torch.get_rng_state().clone(),'strategy':copy.deepcopy(t.pipeline.model.strategy_state),'queue':list(t.pipeline.datamanager.train_unseen_cameras),'step':t.step}
    def restore_sidecar(self,t,s):t.pipeline.model.strategy_state=copy.deepcopy(s['strategy']);t.pipeline.datamanager.train_unseen_cameras=list(s['queue']);t.step=s['step']
    def restore_rng(self,rng):torch.set_rng_state(rng)
    def component_digests(self,t):return (self.state_digest(t.pipeline.state_dict()),self.state_digest(t.pipeline.model.strategy_state),self.state_digest(torch.get_rng_state()))
class Callback:
    def __init__(self):self.func=lambda:None
class Tests(unittest.TestCase):
    def make(self):
        model=Model();model.strategy_state={'n':1}
        dm=types.SimpleNamespace(train_unseen_cameras=[1],eval_unseen_cameras=[2])
        pipeline=torch.nn.Module();pipeline.model=model;pipeline.datamanager=dm
        opt=torch.optim.SGD(model.parameters(),lr=.1)
        scaler=types.SimpleNamespace(state_dict=lambda:{},load_state_dict=lambda x:None)
        trainer=types.SimpleNamespace(pipeline=pipeline,optimizers=types.SimpleNamespace(optimizers={'main':opt},schedulers={}),grad_scaler=scaler,callbacks=[Callback()],step=1001,_start_step=1001)
        return trainer,types.SimpleNamespace(pending=None),Primitive()
    def test_success_and_mutation_are_restored(self):
        t,a,p=self.make();model=t.pipeline.model;cb=t.callbacks[0];fn=cb.func
        with probe_transaction(t,a,p):pass
        with self.assertRaises(StateRefused):
            with probe_transaction(t,a,p):
                model.weight.grad=torch.tensor([9.]);model.info['means2d'].absgrad=torch.tensor([5.]);t.pipeline.datamanager.eval_unseen_cameras.append(3)
                model.step=7;t.step=7;t._start_step=8;model.train(False);cb.func=lambda:1;a.pending='bad'
        self.assertIsNone(model.weight.grad);self.assertFalse(hasattr(model.info['means2d'],'absgrad'))
        self.assertEqual(t.pipeline.datamanager.eval_unseen_cameras,[2]);self.assertEqual((t.step,model.step,t._start_step),(1001,1001,1001))
        self.assertTrue(model.training);self.assertIs(cb.func,fn);self.assertIsNone(a.pending)
    def test_exception_restores_state(self):
        t,a,p=self.make();m=t.pipeline.model
        with self.assertRaises(StateRefused):
            with probe_transaction(t,a,p):
                with torch.no_grad():m.weight.add_(2)
                torch.rand(1);raise ValueError('probe failed')
        self.assertEqual(m.weight.item(),1.)
    def test_unsupported_info_rejected(self):
        t,a,p=self.make();t.pipeline.model.info['bad']=object()
        with self.assertRaises(StateRefused):
            with probe_transaction(t,a,p):pass

if __name__=='__main__':unittest.main()
