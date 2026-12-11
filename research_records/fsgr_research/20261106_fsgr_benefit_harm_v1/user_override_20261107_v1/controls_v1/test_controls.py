import unittest
import torch
from route_contract import choose_route
from feature_steered_strategy import modulated_grow_threshold

class RevisedControls(unittest.TestCase):
    def test_cs_uses_abs_not_signed_and_visible_only(self):
        signed_r=torch.tensor([[[100.,0.],[0.,1.],[1000.,1000.]]])
        signed_c=torch.tensor([[[1.,0.],[0.,1.],[1.,1.]]])
        abs_r=torch.tensor([[[3.,4.],[0.,1.],[100.,100.]]])
        abs_c=torch.tensor([[[0.,10.],[0.,2.],[0.,0.]]])
        visible=torch.tensor([[True,True,False]])
        r=choose_route('CS',signed_r,signed_c,abs_r,abs_c,visible_mask=visible)
        self.assertAlmostEqual(r.magnitude_ratio,2.0,places=6)
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(r.adc_absgrad[visible]),torch.linalg.vector_norm(abs_c[visible])))
        self.assertTrue(torch.equal(r.adc_absgrad,2*abs_r))
    def test_cs_zero_and_error(self):
        z=torch.zeros(1,1,2); one=torch.ones_like(z); mask=torch.ones(1,1,dtype=torch.bool)
        self.assertEqual(choose_route('CS',z,z,z,z,visible_mask=mask).magnitude_ratio,1.)
        with self.assertRaises(ValueError):choose_route('CS',z,z,z,one,visible_mask=mask)
    def test_centered_per_gaussian_factors(self):
        count=torch.tensor([1.,2.,0.,1.]); sums=torch.tensor([0.,1.,0.,1.]); tau=0.001
        threshold=modulated_grow_threshold(tau,sums,count,saliency_lambda=.25)
        mult=tau/threshold
        self.assertAlmostEqual(float(mult.mean()),1.,places=6)
        self.assertLess(threshold[3],tau);self.assertGreater(threshold[0],tau)
        self.assertEqual(float(threshold[2]),float(torch.tensor(tau)))
    def test_zero_observations(self):
        v=modulated_grow_threshold(.1,torch.zeros(2),torch.zeros(2),saliency_lambda=.25)
        self.assertTrue(torch.equal(v,torch.full_like(v,.1)))
    def test_dropped_arm(self):
        z=torch.zeros(1,1,2)
        with self.assertRaises(ValueError):choose_route('C01',z,z,z,z)

if __name__=='__main__':unittest.main(verbosity=2)
