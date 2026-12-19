import tempfile,types,unittest
from pathlib import Path
import torch
from capture import CaptureError,install_capture,capture_scope
class Strategy:
    def __init__(self):self.calls=[]
    def _grow_gs(self,params,optimizers,state,step):self.calls.append(step);return (0,0)
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor([1.]));self.step=3200;self.strategy=Strategy()
        projected=torch.tensor([2.],requires_grad=True);projected.absgrad=torch.tensor([3.]);self.info={'means2d':projected,'width':10}
class Pipeline(torch.nn.Module):
    def __init__(self):super().__init__();self.model=Model()
class Tests(unittest.TestCase):
    def setup_trainer(self):
        p=Pipeline();opt=torch.optim.Adam(p.parameters());return types.SimpleNamespace(step=3200,pipeline=p,optimizers=types.SimpleNamespace(optimizers={'x':opt},schedulers={}),grad_scaler=types.SimpleNamespace(state_dict=lambda:{}))
    def test_capture_before_growth_and_restore_alias(self):
        t=self.setup_trainer();paired=types.SimpleNamespace(capture_sidecar=lambda trainer:{'marker':'sidecar'})
        with tempfile.TemporaryDirectory() as d:
            uninstall=install_capture(t,[3200],d,paired);t.pipeline.model.strategy._grow_gs(None,None,None,3200)
            payload=torch.load(Path(d)/'pre_event_3200.pt',weights_only=False)
            self.assertTrue(torch.equal(payload['means2d_absgrad'],torch.tensor([3.])))
            self.assertEqual(payload['sidecar']['marker'],'sidecar');self.assertFalse(payload['renderer_info']['means2d'].requires_grad)
            self.assertEqual(t.pipeline.model.strategy.calls,[3200]);uninstall();self.assertNotIn('_grow_gs',vars(t.pipeline.model.strategy))
    def test_missing_gradient_fails_before_growth(self):
        t=self.setup_trainer();del t.pipeline.model.info['means2d'].absgrad
        with tempfile.TemporaryDirectory() as d:
            uninstall=install_capture(t,[3200],d,types.SimpleNamespace(capture_sidecar=lambda trainer:{}))
            with self.assertRaises(CaptureError):t.pipeline.model.strategy._grow_gs(None,None,None,3200)
            self.assertEqual(t.pipeline.model.strategy.calls,[])
            with self.assertRaises(CaptureError):uninstall()
    def test_scope_restores_alias_and_preserves_original_error(self):
        t=self.setup_trainer()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'original'):
                with capture_scope(t,[3200],d,types.SimpleNamespace(capture_sidecar=lambda trainer:{})):
                    raise ValueError('original')
            self.assertNotIn('_grow_gs',vars(t.pipeline.model.strategy))
if __name__=='__main__':unittest.main()
