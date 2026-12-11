import types
import contextlib
from unittest.mock import patch
import unittest
import torch
from test_route_adapter import setup, Raster
from scoped_feature_probe import scoped_feature_probe,Refused,COMPONENTS

class Tests(unittest.TestCase):
    def setUp(self):
        p=patch('scoped_feature_probe.probe_transaction',side_effect=lambda *a:contextlib.nullcontext());p.start();self.addCleanup(p.stop)
    def setup_probe(self,arm):
        m,cb,t,adapter=setup('F' if arm=='FA' else arm)
        m._vggt=torch.nn.Linear(1,1).eval().requires_grad_(False)
        m.named_modules=lambda:iter([('model',types.SimpleNamespace(training=True))])
        m.named_parameters=lambda:iter([('teacher.weight',m._vggt.weight)])
        m.parameters=lambda:iter([m._vggt.weight])
        p=torch.tensor([1.,2.],requires_grad=True);z=p*2;z.retain_grad();m.info['means2d']=z
        rgb=Raster.apply(z)
        primitive=types.SimpleNamespace(component_digests=lambda trainer:{key:'a'*64 for key in COMPONENTS},state_digest=lambda value:str(value.detach().tolist()))
        return m,cb,t,adapter,rgb,primitive
    def test_all_arms_capture_before_s_zero(self):
        for arm in ('F','R','S','FA'):
            with self.subTest(arm=arm):
                m,cb,t,adapter,rgb,primitive=self.setup_probe(arm)
                with scoped_feature_probe(adapter,arm,t,primitive) as probe:
                    losses=m.get_loss_dict({'image':rgb,'rgb':rgb},{})
                    self.assertTrue(torch.any(probe.result['gradient']['raw']!=0))
                    self.assertEqual(bool(torch.any(probe.result['gradient']['applied']!=0)),arm!='S')
                    self.assertEqual(probe.result['before'],probe.result['after'])
                    (8*sum(losses.values())).backward();cb.func(step=10)
                self.assertIsNone(adapter._u2_feature_probe);self.assertIsNone(probe.trainer)
    def test_missing_capture_and_changed_state_fail(self):
        m,cb,t,adapter,rgb,primitive=self.setup_probe('S')
        with self.assertRaises(Refused):
            with scoped_feature_probe(adapter,'S',t,primitive):pass
        self.assertIsNone(adapter._u2_feature_probe)
        calls=[]
        def changes(trainer):
            calls.append(1);return {key:('a' if len(calls)==1 else 'b')*64 for key in COMPONENTS}
        primitive.component_digests=changes
        with self.assertRaisesRegex(Refused,'state or module mode'):
            with scoped_feature_probe(adapter,'S',t,primitive):m.get_loss_dict({'image':rgb,'rgb':rgb},{})
        self.assertIsNone(adapter._u2_feature_probe)
    def test_alias_and_unsupported_info_fail(self):
        for invalid in ('alias','object'):
            m,cb,t,adapter,rgb,primitive=self.setup_probe('F')
            m.info['extra']=m.info['means2d'].view(-1) if invalid=='alias' else object()
            with self.assertRaises(Refused):
                with scoped_feature_probe(adapter,'F',t,primitive):m.get_loss_dict({'image':rgb,'rgb':rgb},{})
            self.assertIsNone(adapter._u2_feature_probe)
    def test_missing_inventory_fails(self):
        m,cb,t,adapter,rgb,primitive=self.setup_probe('F')
        primitive.component_digests=lambda trainer:{'rng':'a'*64}
        with self.assertRaisesRegex(Refused,'incomplete'):
            with scoped_feature_probe(adapter,'F',t,primitive):m.get_loss_dict({'image':rgb,'rgb':rgb},{})
        self.assertIsNone(adapter._u2_feature_probe)

if __name__=='__main__':unittest.main()
