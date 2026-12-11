import unittest
import torch
from test_route_adapter import setup, Raster
from scoped_feature_probe import scoped_feature_probe,Refused

class Tests(unittest.TestCase):
    def test_all_arms_capture_before_s_zero(self):
        for arm in ('F','R','S','FA'):
            with self.subTest(arm=arm):
                m,cb,t,adapter=setup('F' if arm=='FA' else arm)
                m._vggt=torch.nn.Linear(1,1).eval().requires_grad_(False)
                p=torch.tensor([1.,2.],requires_grad=True);z=p*2;z.retain_grad();m.info['means2d']=z
                rgb=Raster.apply(z)
                with scoped_feature_probe(adapter,arm) as probe:
                    losses=m.get_loss_dict({'image':rgb,'rgb':rgb},{})
                    self.assertTrue(torch.any(probe.result['raw']!=0))
                    self.assertEqual(bool(torch.any(probe.result['applied']!=0)),arm!='S')
                    (8*sum(losses.values())).backward();cb.func(step=10)
                self.assertIsNone(adapter._u2_feature_probe)
    def test_failure_and_missing_capture_restore_scope(self):
        m,cb,t,adapter=setup('S')
        with self.assertRaises(Refused):
            with scoped_feature_probe(adapter,'S'):pass
        self.assertIsNone(adapter._u2_feature_probe)
        with self.assertRaises(Refused):
            with scoped_feature_probe(adapter,'FA'):pass
        self.assertIsNone(adapter._u2_feature_probe)

if __name__=='__main__':unittest.main()
