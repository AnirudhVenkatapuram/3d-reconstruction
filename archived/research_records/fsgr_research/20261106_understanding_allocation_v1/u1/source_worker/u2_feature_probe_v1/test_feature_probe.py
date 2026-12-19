import unittest
import torch
from feature_probe import inspect_cpu,run_live,Refused,CpuOneShotLossHook

class Tests(unittest.TestCase):
    def setUp(self):
        self.teacher=torch.nn.Linear(2,2).eval().requires_grad_(False)
        self.rgb=torch.tensor([1.,2.],requires_grad=True)
        self.feature=self.teacher(self.rgb).square().sum()
    def test_f_and_s_same_graph_no_accumulation(self):
        before=torch.get_rng_state().clone()
        f=inspect_cpu(self.feature,self.feature,self.rgb,self.teacher,route='F')
        s=inspect_cpu(self.feature,self.feature*0,self.rgb,self.teacher,route='S')
        self.assertTrue(torch.equal(f['raw'],s['raw']))
        self.assertTrue(torch.all(s['applied']==0))
        self.assertIsNone(self.rgb.grad)
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.feature.backward();self.assertIsNotNone(self.rgb.grad)
    def test_one_shot_hook_same_computation_all_routes(self):
        for route in ('F','R','S','FA'):
            calls=[]
            hook=CpuOneShotLossHook(lambda outputs,batch,metrics: (calls.append('forward') or {'perceptual_vggt':self.feature}),self.teacher,route)
            losses,receipt=hook({'rgb':self.rgb},{})
            self.assertEqual(calls,['forward'])
            self.assertTrue(torch.any(receipt['raw']!=0))
            if route=='S':self.assertTrue(torch.all(receipt['applied']==0))
            else:self.assertTrue(torch.equal(receipt['raw'],receipt['applied']))
            self.assertIsNone(hook._loss);self.assertIsNone(hook._teacher)
            with self.assertRaises(Refused):hook({'rgb':self.rgb},{})
    def test_invalid_routes_teacher_and_disconnected_graph(self):
        with self.assertRaises(Refused):inspect_cpu(self.feature,self.feature,self.rgb,self.teacher,route='S')
        self.teacher.train()
        with self.assertRaises(Refused):inspect_cpu(self.feature,self.feature,self.rgb,self.teacher,route='F')
        self.teacher.eval();other=torch.tensor(1.,requires_grad=True)
        with self.assertRaises(Refused):inspect_cpu(other,other,self.rgb,self.teacher,route='F')
        with self.assertRaises(Refused):run_live()

if __name__=='__main__':unittest.main()
