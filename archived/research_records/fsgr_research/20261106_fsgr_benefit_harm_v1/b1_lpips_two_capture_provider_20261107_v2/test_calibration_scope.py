from contextlib import contextmanager
import types
import unittest
from unittest.mock import patch
import calibration_scope as scope
import resource_guard

class ScopeTest(unittest.TestCase):
    def test_guard_order_and_no_route_or_optimizer(self):
        calls=[]
        model=types.SimpleNamespace(_maybe_load_vggt=lambda:calls.append('teacher') or object())
        trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=model))
        @contextmanager
        def resource(*a,**kw):calls.append('resource_enter');yield;calls.append('resource_exit')
        @contextmanager
        def binding(*a,**kw):calls.append('binding_enter');yield {};calls.append('binding_exit')
        def view(*args):calls.append('view_check')
        def render():calls.append('render');return {'rgb':'fake'}
        def measure(**kw):calls.append('gradients');return {'synthetic':True}
        with patch.object(scope,'guarded_callbacks',resource),patch.object(scope,'_bound_training_inputs',binding),patch.object(scope.calibration,'verify_view_identity',view),patch.object(scope.calibration,'measure_rgb_gradients',measure):
            with scope._training_scope(trainer,{}, {'task_id':'toy'},abort_sink=None,event_sink=None,expected_cache_class=None,expected_teacher_class=None):
                result=scope._measure_view(trainer,None,{},[],{},'f',render,None,None)
        self.assertEqual(result,{'synthetic':True})
        self.assertEqual(calls,['resource_enter','binding_enter','view_check','teacher','render','gradients','binding_exit','resource_exit'])
    def test_bad_view_never_loads_teacher(self):
        teacher=[];trainer=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=types.SimpleNamespace(_maybe_load_vggt=lambda:teacher.append(1))))
        with patch.object(scope.calibration,'verify_view_identity',side_effect=ValueError('bad view')):
            with self.assertRaises(ValueError):scope._measure_view(trainer,None,{},[],{},'f',None,None,None)
        self.assertEqual(teacher,[])
    def test_resource_guard_accepts_only_calibration_task(self):
        self.assertIsNotNone(resource_guard.TASK.fullmatch('B2C_CALIB_t02_t04_s42_train16_vggt_lpips_alex'))
        self.assertIsNone(resource_guard.TASK.fullmatch('B2_t02_s42_r0_C10_off_splatfacto_vggt'))
    def test_public_execution_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):scope.collect()

if __name__=='__main__':unittest.main()
