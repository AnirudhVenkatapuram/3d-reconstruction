import contextlib
import types
import unittest
from bounded_iteration import Bounds, CorrectnessOnly, Refused, CpuMockTrainer

class BoundTests(unittest.TestCase):
    def test_full_fit_and_public_run_stopped(self):
        x=CorrectnessOnly(object(),Bounds(1001,1))
        for fun in (x.train,x.run):
            with self.assertRaises(Refused):fun()
        for n in (0,2,30000,True):
            with self.assertRaises(Refused):Bounds(1001,n)
    def test_order_one_use_and_scope_cleanup_on_failure(self):
        events=[]
        class Callback:
            def run_callback_at_location(self,step,location):events.append((location,step))
        @contextlib.contextmanager
        def scope():
            events.append('enter')
            try:yield
            finally:events.append('exit')
        trainer=CpuMockTrainer([Callback()])
        worker=CorrectnessOnly(trainer,Bounds(1001,1))
        result=worker._cpu_test_sequencing(lambda t,s:events.append(('train',s)),scope(),'before','after',mode='state_update_correctness')
        self.assertIsNone(result)
        self.assertEqual(events,['enter',('before',1001),('train',1001),('after',1001),'exit'])
        with self.assertRaises(Refused): worker._cpu_test_sequencing(lambda *a:None,scope(),'before','after',mode='state_update_correctness')
        w=CorrectnessOnly(trainer,Bounds(1001,1))
        def fail(*args): raise ValueError('failure')
        with self.assertRaises(ValueError):w._cpu_test_sequencing(fail,scope(),'before','after',mode='state_update_correctness')
        self.assertEqual(events[-1],'exit')
    def test_no_gradient_mode(self):
        w=CorrectnessOnly(CpuMockTrainer([]),Bounds(1001,1))
        with self.assertRaises(Refused):w._cpu_test_sequencing(lambda *a:None,contextlib.nullcontext(),None,None,mode='gradient_only')

if __name__ == '__main__':unittest.main()
