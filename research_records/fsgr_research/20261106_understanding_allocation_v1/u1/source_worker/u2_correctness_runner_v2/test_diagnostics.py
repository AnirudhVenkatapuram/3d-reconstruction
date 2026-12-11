import unittest
import torch
import diagnostics as d

class DiagnosticsTest(unittest.TestCase):
    def test_gradient_detects_changes_and_zero(self):
        args = [torch.tensor(1.),torch.tensor(1.),{'a':torch.tensor([1.,2.])},{'a':torch.tensor([1.,2.])},torch.tensor([2.]),torch.tensor([0.]),torch.tensor([3.]),torch.tensor([3.])]
        self.assertTrue(d.compare_gradient_probe(*args,atol=0,rtol=0)['absgrad_equal'])
        for index, value in [(1,torch.tensor(2.)),(4,torch.tensor([0.])),(5,torch.tensor([1.])),(7,torch.tensor([4.]))]:
            changed=args.copy();changed[index]=value
            with self.assertRaises(d.DiagnosticFailure): d.compare_gradient_probe(*changed,atol=0,rtol=0)
    def test_odd_map_shift_and_selected_parent_difference(self):
        a=torch.arange(15.).reshape(3,5); b=torch.roll(a,(1,2),(0,1))
        x=torch.tensor([True,False]);y=~x
        self.assertTrue(d.compare_map_probe(a,b,x,y)['half_shift'])
        with self.assertRaises(d.DiagnosticFailure): d.compare_map_probe(a,a,x,y)
        with self.assertRaises(d.DiagnosticFailure): d.compare_map_probe(a,b,x,x)

if __name__ == '__main__':unittest.main()
