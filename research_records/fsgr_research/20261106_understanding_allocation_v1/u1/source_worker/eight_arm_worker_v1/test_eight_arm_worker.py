import copy
import hashlib
import tempfile
import types
import unittest
from pathlib import Path
from eight_arm_worker import ARMS,model_config_for_arm,source_identity,bind_candidate,IncompleteWorker
from worker_skeleton import NotReleased

class TestArms(unittest.TestCase):
    def setUp(self):
        self.native=types.SimpleNamespace(_target='actual native',use_absgrad=True,alpha=17)
    def test_eight_distinct_prespecified_policies(self):
        self.assertEqual(set(ARMS),{'N','Z','S','F','R','A','T','FA'})
        for arm,p in ARMS.items():
            cfg,policy=model_config_for_arm(self.native,lambda:types.SimpleNamespace(_target='wrapper'),arm)
            self.assertEqual(policy,p); self.assertIsNot(cfg,self.native); self.assertTrue(cfg.use_absgrad)
            if arm=='N': self.assertEqual(cfg._target,'actual native'); continue
            self.assertEqual(cfg._target,'wrapper'); self.assertEqual(cfg.enable_perceptual_loss,p['feature'])
            self.assertEqual(cfg.beta,1e-5 if p['feature'] else 0.)
            self.assertFalse(cfg.saliency_weighted_l1); self.assertEqual(cfg.densify_saliency_lambda,0.)
        self.assertEqual(self.native._target,'actual native')
        self.assertEqual(ARMS['A']['map'],'aligned'); self.assertEqual(ARMS['T']['map'],'shifted')
        self.assertEqual(ARMS['F']['route'],'F'); self.assertEqual(ARMS['R']['route'],'R')
    def test_source_hash_rejects_change(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'source'; f.write_text('a'); expected=hashlib.sha256(b'a').hexdigest()
            self.assertEqual(source_identity(f,expected),expected)
            f.write_text('b')
            with self.assertRaises(RuntimeError): source_identity(f,expected)
            with self.assertRaises(ValueError): source_identity(f,'bad')
    def test_nonrouted_arms_fail_before_setup_and_train(self):
        for arm in ('N','Z','A','T','FA'):
            class Trainer:
                def setup(self): raise AssertionError('must not enter')
                def train_iteration(self,step): raise AssertionError('must not train')
            bind_candidate(Trainer,arm,'after',None,capture='t02'); t=Trainer()
            with self.assertRaises(IncompleteWorker): t.setup()
            with self.assertRaises(NotReleased): t.train_iteration(1001)
    def test_routed_arms_always_block_training(self):
        for arm in ('S','F','R'):
            class Trainer:
                def setup(self): raise AssertionError('not invoked')
                def train_iteration(self,step): raise AssertionError('must not train')
            bind_candidate(Trainer,arm,'after',lambda trainer:{},capture='t02')
            with self.assertRaises(NotReleased): Trainer().train_iteration(1001)
    def test_bad_arm_fails(self):
        with self.assertRaises(ValueError): model_config_for_arm(self.native,lambda:None,'unknown')

if __name__=='__main__': unittest.main()
