import unittest
import torch
from route_reference import capture, apply

def run(route):
    torch.manual_seed(7)
    param=torch.nn.Parameter(torch.tensor([1.,2.]))
    opt=torch.optim.Adam([param],lr=0.01)
    projected=param*2; projected.retain_grad()
    photo=((projected-torch.tensor([1.,0.]))**2).sum()
    feature=(projected[0]-3*projected[1])**2
    ref=capture(photo,projected,8.)
    assert projected.grad is None and param.grad is None and not opt.state
    total=photo+(feature if route != 'S' else 0*feature)
    (total*8.).backward()
    pgrad=param.grad.clone(); combined=projected.grad.clone()
    # Mimic optimizer unscaling of parameter gradients only, then optimizer step.
    param.grad.div_(8.); opt.step()
    postparam=param.detach().clone(); poststate={k:v.clone() if torch.is_tensor(v) else v for k,v in opt.state[param].items()}
    apply(ref,projected,route)
    return pgrad,combined,projected.grad.clone(),postparam,poststate

class RouteTests(unittest.TestCase):
    def test_fr_same_continuous_gradient_and_optimizer_with_adc_difference(self):
        f=run('F'); r=run('R')
        torch.testing.assert_close(f[0],r[0]); torch.testing.assert_close(f[1],r[1]); torch.testing.assert_close(f[3],r[3])
        for key in f[4]: torch.testing.assert_close(f[4][key],r[4][key])
        self.assertFalse(torch.equal(f[2],r[2]))
        torch.testing.assert_close(r[2],torch.tensor([16.,64.]))
    def test_s_zero_feature_gradient_but_same_extra_photo_capture(self):
        s=run('S')
        torch.testing.assert_close(s[0],torch.tensor([32.,128.]))
        torch.testing.assert_close(s[1],s[2])
    def test_fail_closed_and_preserve_prior_intermediate_gradient(self):
        p=torch.tensor([1.,2.],requires_grad=True); z=p*2; z.retain_grad(); z.grad=torch.tensor([3.,4.])
        photo=z.square().sum()
        with self.assertRaises(ValueError): capture(photo,z,0.)
        with self.assertRaises(ValueError): capture(photo,z,1.,absgrad=True)  # no absgrad-writing rasterizer
        c=capture(photo,z,1.); torch.testing.assert_close(z.grad,torch.tensor([3.,4.]))
        with self.assertRaises(ValueError): apply(c,z,'wrong')
        with self.assertRaises(ValueError): apply(c,p*2,'R')
        with self.assertRaises(ValueError): apply(c,z,'R',absgrad=True)
    def test_disconnected_and_nonfinite_fail(self):
        p=torch.tensor([1.],requires_grad=True); z=p*2; z.retain_grad()
        with self.assertRaises(RuntimeError): capture(p.sum(),z,1.)
        with self.assertRaises(ValueError): capture((z*float('nan')).sum(),z,1.)
        self.assertIsNone(z.grad)

if __name__ == '__main__': unittest.main()

class FakeRaster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means):
        ctx.save_for_backward(means)
        return means.square()
    @staticmethod
    def backward(ctx, grad):
        means, = ctx.saved_tensors
        means.absgrad = (2*means*grad).abs()
        return 2*means*grad

class AbsgradTests(unittest.TestCase):
    def test_absgrad_capture_restore_and_replacement(self):
        p=torch.tensor([1.,2.],requires_grad=True); m=p*2; m.retain_grad()
        image=FakeRaster.apply(m); photo=image.sum(); feature=-0.5*image.sum()
        prior=torch.tensor([21.,22.]); m.absgrad=prior
        c=capture(photo,m,8.,absgrad=True)
        self.assertIs(m.absgrad,prior); self.assertIsNone(m.grad); self.assertIsNone(p.grad)
        torch.testing.assert_close(c.photo_scaled,torch.tensor([32.,64.]))
        ((photo+feature)*8).backward(); combined=m.absgrad.clone(); gradient=p.grad.clone()
        self.assertFalse(torch.equal(combined,c.photo_scaled))
        apply(c,m,'R',absgrad=True)
        torch.testing.assert_close(m.absgrad,c.photo_scaled); torch.testing.assert_close(p.grad,gradient)
        with self.assertRaises(ValueError): apply(c,m,'F',absgrad=False)
    def test_missing_absgrad_fails(self):
        p=torch.tensor([1.],requires_grad=True); m=p*2; m.retain_grad()
        with self.assertRaises(ValueError): capture(m.sum(),m,1.,absgrad=True)
        self.assertFalse(hasattr(m,'absgrad'))
