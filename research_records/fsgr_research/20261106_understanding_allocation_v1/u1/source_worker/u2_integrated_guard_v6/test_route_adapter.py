import types
import unittest
import torch
from adapter import RoutedAdapter

class Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x): ctx.save_for_backward(x); return x.square()
    @staticmethod
    def backward(ctx,g):
        x,=ctx.saved_tensors; x.absgrad=(2*x*g).abs(); return 2*x*g
class Scaler:
    def __init__(self): self.scale=8.
    def get_scale(self): return self.scale
class Model:
    def __init__(self):
        self.strategy=types.SimpleNamespace(absgrad=True,key_for_gradient='means2d')
        self.config=types.SimpleNamespace(enable_perceptual_loss=True,beta=1e-5)
        self.step=10; self.info={}; self.seen=[]
    def get_loss_dict(self,outputs,batch,metrics_dict=None):
        image=outputs['image']; return {'main_loss':image.sum(), 'perceptual_vggt':-0.5*image.sum()}
    def step_post_backward(self,step): self.seen.append(self.info['means2d'].absgrad.clone())
class Callback:
    def __init__(self,m):
        self.func=m.step_post_backward; self.where_to_run=['after']; self.args=[]; self.kwargs={}; self.iters=None; self.update_every_num_iters=None

def setup(route):
    m=Model(); cb=Callback(m); t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[cb],gradient_accumulation_steps={'all':1},optimizers=types.SimpleNamespace(parameters={'all':object()}),grad_scaler=Scaler())
    a=RoutedAdapter(t,route,'after').install()
    return m,cb,t,a

def forward(m):
    p=torch.tensor([1.,2.],requires_grad=True); z=p*2; z.retain_grad(); m.info['means2d']=z
    loss=m.get_loss_dict({'image':Raster.apply(z)}, {})
    return p,z,loss

class AdapterTests(unittest.TestCase):
    def test_f_r_same_applied_gradient_different_adc(self):
        results=[]
        for route in ('F','R'):
            m,cb,t,a=setup(route); p,z,loss=forward(m)
            self.assertIsNone(p.grad); self.assertFalse(hasattr(z,'absgrad'))
            (8*sum(loss.values())).backward(); pg=p.grad.clone(); before=z.absgrad.clone()
            cb.func(step=10); self.assertIsNone(a.pending)
            results.append((pg,before,m.seen[0]))
            with self.assertRaises(RuntimeError): cb.func(step=10)
        torch.testing.assert_close(results[0][0],results[1][0])
        torch.testing.assert_close(results[0][1],results[1][1])
        self.assertFalse(torch.equal(results[0][2],results[1][2]))
        torch.testing.assert_close(results[1][2],torch.tensor([32.,64.]))
    def test_nested_feature_map_wrappers_preserve_combined_gradient(self):
        results=[]
        for map_enabled in (False,True):
            m=Model();cb=Callback(m)
            t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[cb],gradient_accumulation_steps={'all':1},optimizers=types.SimpleNamespace(parameters={'all':object()}),grad_scaler=Scaler())
            if map_enabled:
                original=m.get_loss_dict
                def map_loss(outputs,batch,metrics_dict=None):
                    result=original(outputs,batch,metrics_dict);m.info['saliency_map']=torch.tensor([.2,.8]);return result
                m.get_loss_dict=map_loss
            RoutedAdapter(t,'F','after').install()
            p,z,loss=forward(m);total=sum(loss.values());(8*total).backward();before=z.absgrad.clone();gradient=p.grad.clone()
            cb.func(step=10);results.append((total.detach(),gradient,before,m.seen[0]))
        for ordinary,mapped in zip(results[0],results[1]):torch.testing.assert_close(ordinary,mapped)
    def test_s_live_zero(self):
        m,cb,t,a=setup('S'); p,z,loss=forward(m)
        self.assertTrue(loss['perceptual_vggt'].requires_grad)
        (8*sum(loss.values())).backward(); torch.testing.assert_close(p.grad,torch.tensor([64.,128.]))
        cb.func(step=10)
    def test_stale_scale_and_duplicate_capture_fail(self):
        m,cb,t,a=setup('R'); p,z,loss=forward(m)
        with self.assertRaises(RuntimeError): forward(m)
        (8*sum(loss.values())).backward(); t.grad_scaler.scale=4.
        with self.assertRaises(RuntimeError): cb.func(step=10)
        self.assertEqual(len(m.seen),0)
    def test_install_rejects_bad_callback_and_config(self):
        m=Model(); cb=Callback(m); t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[cb,cb],gradient_accumulation_steps={'all':1},optimizers=types.SimpleNamespace(parameters={'all':object()}),grad_scaler=Scaler())
        with self.assertRaises(RuntimeError): RoutedAdapter(t,'F','after').install()
        t.callbacks=[cb]; t.gradient_accumulation_steps={'all':2}
        with self.assertRaises(RuntimeError): RoutedAdapter(t,'F','after').install()
        t.gradient_accumulation_steps={'all':1}; cb.where_to_run=['before','after']
        with self.assertRaises(RuntimeError): RoutedAdapter(t,'F','after').install()
        cb.where_to_run=['after']; m.strategy.absgrad=False
        with self.assertRaises(RuntimeError): RoutedAdapter(t,'F','after').install()

if __name__=='__main__': unittest.main()

class RealDefaultAccumulationTests(unittest.TestCase):
    def test_empty_default_one_accepted_and_two_rejected(self):
        from collections import defaultdict
        m=Model();cb=Callback(m)
        t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[cb],gradient_accumulation_steps=defaultdict(lambda:1),optimizers=types.SimpleNamespace(parameters={'a':object(),'b':object()}),grad_scaler=Scaler())
        RoutedAdapter(t,'F','after').install()
        m=Model();cb=Callback(m)
        t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[cb],gradient_accumulation_steps=defaultdict(lambda:1,{'b':2}),optimizers=types.SimpleNamespace(parameters={'a':object(),'b':object()}),grad_scaler=Scaler())
        with self.assertRaises(RuntimeError):RoutedAdapter(t,'F','after').install()
