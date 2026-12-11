import types
import unittest
import torch
from diagnostic_collector import capture_boundary,capture_adc_consumption,CollectionFailure

class Tests(unittest.TestCase):
    def test_exact_consumed_value_and_restore(self):
        class Strategy:
            def step_post_backward(self,**kwargs): self.received=kwargs['info']['means2d'].absgrad.clone()
        s=Strategy();tensor=torch.tensor([1.]);tensor.absgrad=torch.tensor([2.])
        model=types.SimpleNamespace(strategy=s,info={'means2d':tensor})
        trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model))
        with capture_adc_consumption(trainer,1001) as receipt:
            tensor.absgrad=torch.tensor([7.])
            s.step_post_backward(step=1001,info=model.info)
        self.assertTrue(torch.equal(receipt['absgrad'],torch.tensor([7.])))
        tensor.absgrad[0]=99
        self.assertEqual(receipt['absgrad'].item(),7)
        self.assertNotIn('step_post_backward',s.__dict__)
        with self.assertRaises(CollectionFailure):
            with capture_adc_consumption(trainer,1001): pass
        self.assertNotIn('step_post_backward',s.__dict__)
    def test_direct_gradients_and_loss(self):
        model=torch.nn.Linear(1,1,bias=False);model.info={}
        model.weight.grad=torch.tensor([[2.]])
        trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model))
        primitive=types.SimpleNamespace(state_digest=lambda x: float(x.sum()) if isinstance(x,torch.Tensor) else 'losses',component_digests=lambda t:{'rng':'state'})
        result=capture_boundary(trainer,primitive,'after_iteration',losses=(torch.tensor(4.),{'main':torch.tensor(4.)},{}))
        self.assertEqual(result['loss'],4.);self.assertEqual(result['parameter_gradients']['weight'],2.)
        self.assertIsNone(result['means2d_absgrad'])
        with self.assertRaises(CollectionFailure):capture_boundary(trainer,primitive,'invented')

if __name__=='__main__':unittest.main()
