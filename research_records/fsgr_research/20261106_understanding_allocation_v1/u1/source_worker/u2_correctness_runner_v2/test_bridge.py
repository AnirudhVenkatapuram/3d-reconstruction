import contextlib
import types
import unittest
import bridge

class BridgeTest(unittest.TestCase):
    def test_source_snapshot_and_hard_stop(self):
        self.assertTrue(bridge.verify_snapshot())
        with self.assertRaises(bridge.Unavailable): bridge.prepare_candidate()
    def test_scope_restores_and_requires_restored_state(self):
        events=[]
        @contextlib.contextmanager
        def scope(*args, **kwargs):
            events.append('enter')
            try: yield {'pre_step_check':lambda:events.append('check'), 'precheck':{}}
            finally: events.append('exit')
        driver=types.SimpleNamespace(verify_snapshot=lambda *args:events.append('pin'))
        candidate=types.SimpleNamespace(snapshot_dir='p',snapshot_sha='sha')
        receipt={'component_digests_verified':True,'first_rgb_verified':True,'first_photo_loss_verified':True,'first_photo_loss_basis':'same-source whole native loss dictionary digest'}
        trainer=types.SimpleNamespace(_u2_restored_receipt=receipt)
        iteration=types.SimpleNamespace(automatic_guarded_recording=scope)
        kw=dict(task_dir='p',owner_sha256='sha',slurm_id='1',callback_type=None,before_location=None)
        self.assertEqual(bridge._mockable_scope_inspection(driver,iteration,candidate,trainer,**kw),'scope-inspected-no-training')
        self.assertEqual(events,['pin','enter','check','exit'])
        receipt['first_rgb_verified']=False
        with self.assertRaises(bridge.Unavailable): bridge._mockable_scope_inspection(driver,iteration,candidate,trainer,**kw)

if __name__ == '__main__': unittest.main()
