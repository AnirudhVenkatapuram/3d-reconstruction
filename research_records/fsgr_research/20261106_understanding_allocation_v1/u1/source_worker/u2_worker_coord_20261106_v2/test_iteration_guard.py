import tempfile,types,unittest
from pathlib import Path
from nerfstudio.engine.callbacks import TrainingCallback,TrainingCallbackLocation as Loc
from iteration_guard import bind_precheck,automatic_guarded_recording
from resource_guard import LIMIT,ResourceAbort
from test_integrated_driver import case

class Model:
    def __init__(self,events):self.step=0;self.events=events
    def step_cb(self,optimizers,step):self.step=step;self.events.append('model_step')
class Tests(unittest.TestCase):
    def test_real_callback_is_last_before_and_restored(self):
        events=[];m=Model(events);step=TrainingCallback([Loc.BEFORE_TRAIN_ITERATION],m.step_cb,args=[object()])
        def other(step):events.append('other')
        othercb=TrainingCallback([Loc.BEFORE_TRAIN_ITERATION],other)
        t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[step,othercb]);before=list(t.callbacks)
        with bind_precheck(t,lambda:events.append('check'),callback_type=TrainingCallback,before_location=Loc.BEFORE_TRAIN_ITERATION):
            for cb in t.callbacks:cb.run_callback_at_location(1001,Loc.BEFORE_TRAIN_ITERATION)
            self.assertEqual(events,['model_step','other','check'])
            with self.assertRaises(RuntimeError):t.callbacks[-1].run_callback_at_location(1001,Loc.BEFORE_TRAIN_ITERATION)
        self.assertEqual(t.callbacks,before)
    def test_missing_step_callback_and_changed_order_fail_closed(self):
        events=[];m=Model(events);t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[])
        with self.assertRaises(RuntimeError):
            with bind_precheck(t,lambda:None,callback_type=TrainingCallback,before_location=Loc.BEFORE_TRAIN_ITERATION):pass
        t.callbacks=[TrainingCallback([Loc.BEFORE_TRAIN_ITERATION],m.step_cb,args=[object()])]
        with self.assertRaises(RuntimeError):
            with bind_precheck(t,lambda:None,callback_type=TrainingCallback,before_location=Loc.BEFORE_TRAIN_ITERATION):t.callbacks.reverse()
        self.assertEqual(len(t.callbacks),1)
    def test_initial_overcap_aborts_before_callback_or_tape(self):
        class Big:
            def __len__(self):return LIMIT+1
        with tempfile.TemporaryDirectory() as d:
            c,t,opt,state,out,owner=case('Z',d);t.pipeline.model.gauss_params={'means':Big()};t.callbacks=[]
            with self.assertRaises(ResourceAbort):
                with automatic_guarded_recording(c,t,task_dir=out,owner_sha256=owner,slurm_id='123_0',callback_type=TrainingCallback,before_location=Loc.BEFORE_TRAIN_ITERATION):pass
            self.assertTrue((out/'RESOURCE_ABORT.json').exists());self.assertFalse((out/'donor_tape').exists());self.assertEqual(t.callbacks,[])
    def test_iteration_boundary_aborts_before_training_method(self):
        class Big:
            def __len__(self):return LIMIT+1
        with tempfile.TemporaryDirectory() as d:
            c,t,opt,state,out,owner=case('F',d);model=t.pipeline.model;events=[]
            def set_step(self,optimizers,step):self.step=step;events.append('model_step')
            model.step_cb=types.MethodType(set_step,model)
            t.callbacks=[TrainingCallback([Loc.BEFORE_TRAIN_ITERATION],model.step_cb,args=[object()])]
            with self.assertRaises(ResourceAbort):
                with automatic_guarded_recording(c,t,task_dir=out,owner_sha256=owner,slurm_id='123_0',callback_type=TrainingCallback,before_location=Loc.BEFORE_TRAIN_ITERATION):
                    model.gauss_params={'means':Big()}
                    for cb in t.callbacks:cb.run_callback_at_location(1101,Loc.BEFORE_TRAIN_ITERATION)
            self.assertTrue((out/'RESOURCE_ABORT.json').exists());self.assertEqual(events,['model_step']);self.assertEqual(len(t.callbacks),1)
