import copy
import tempfile
import unittest
from pathlib import Path
from restore import make_verifier, file_sha256

KEYS=['pipeline','optimizers','schedulers','scaler','strategy','camera_queue','camera_sampler','train_cameras','rng']
class Trainer: pass
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); root=Path(self.tmp.name)
        self.ck=root/'checkpoint'; self.ck.write_bytes(b'checkpoint'); self.sc=root/'sidecar'; self.sc.write_bytes(b'sidecar')
        self.components={k:'a'*64 for k in KEYS}; self.first={'rgb':'b'*64,'camera':'c'*64,'stem':'train_01','photo_loss':'d'*64}
        self.meta=dict(checkpoint=str(self.ck),checkpoint_sha256=file_sha256(self.ck),sidecar_sha256=file_sha256(self.sc),component_digests=self.components,first_forward=self.first)
        self.t=Trainer(); self.t.state=None; self.restores=0
    def tearDown(self): self.tmp.cleanup()
    def verifier(self,first=None,digests=None):
        def restore(t,side): self.restores+=1; t.state=copy.deepcopy(self.components)
        return make_verifier(self.meta,self.sc,load_sidecar=lambda p:{'rng':'rng'},rebind=lambda t:['means'],restore_sidecar=restore,restore_rng=lambda rng:None,digests=digests or (lambda t:t.state),first_forward=first or (lambda t:copy.deepcopy(self.first)))
    def test_valid_receipt_and_restored_twice(self):
        r=self.verifier()(self.t); self.assertTrue(r['first_photo_loss_verified']); self.assertEqual(self.restores,2)
    def test_file_hash_mismatch_fails(self):
        v=self.verifier(); self.sc.write_bytes(b'changed')
        with self.assertRaises(RuntimeError): v(self.t)
        self.assertEqual(self.restores,0)
    def test_component_and_photo_mismatch_fail_and_restore_after_probe(self):
        bad=copy.deepcopy(self.first); bad['photo_loss']='f'*64
        with self.assertRaises(RuntimeError): self.verifier(first=lambda t:bad)(self.t)
        self.assertEqual(self.restores,2)
        with self.assertRaises(RuntimeError): self.verifier(digests=lambda t:{}) (self.t)
    def test_meta_cannot_be_mutated_to_authorize_changed_file(self):
        v=self.verifier()
        self.sc.write_bytes(b'changed')
        self.meta['sidecar_sha256']=file_sha256(self.sc)
        with self.assertRaises(RuntimeError): v(self.t)
    def test_file_mutated_during_probe_fails(self):
        def mutate(t):
            self.ck.write_bytes(b'changed')
            return copy.deepcopy(self.first)
        with self.assertRaises(RuntimeError): self.verifier(first=mutate)(self.t)
        self.assertEqual(self.restores,2)
    def test_incomplete_metadata_fails(self):
        del self.meta['component_digests']['rng']
        with self.assertRaises(ValueError): self.verifier()
        self.meta['component_digests']['rng']='a'*64; self.meta['checkpoint_sha256']='bad'
        with self.assertRaises(ValueError): self.verifier()
    def test_probe_damages_state_and_restore_fails_closed(self):
        self.t.n=0
        def digest(t):
            t.n+=1
            return self.components if t.n==1 else {}
        with self.assertRaises(RuntimeError): self.verifier(digests=digest)(self.t)

if __name__=='__main__': unittest.main()

class SkeletonIntegrationTest(Tests):
    def test_verifier_receipt_integrates_but_training_remains_blocked(self):
        import sys
        from pathlib import Path
        worker_dir=Path(__file__).resolve().parents[1]/'paired_worker_skeleton_v1'
        sys.path.insert(0,str(worker_dir))
        try:
            from worker_skeleton import bind_paused_worker,NotReleased
            from test_worker_skeleton import make_trainer
            worker=make_trainer()
            bind_paused_worker(worker,'R','after',self.verifier())
            trainer=worker(); trainer.setup()
            self.assertTrue(trainer._u2_restored_receipt['component_digests_verified'])
            with self.assertRaises(NotReleased): trainer.train_iteration(1001)
        finally:
            sys.path.remove(str(worker_dir))
