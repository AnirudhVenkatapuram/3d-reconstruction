import contextlib,types,unittest
from unittest.mock import patch
import bounded_correctness as b
from refinement_schedule import FrozenSchedule,ScheduleRefused
from test_refinement_schedule import Strategy

class Tests(unittest.TestCase):
    def build(self,fire):
        calls=[];strategy=Strategy()
        class Base:
            def train_iteration(self,step):calls.append(step)
        class Paused(Base):pass
        class Correct(Paused):pass
        Paused._u2_correctness_class=Correct;Paused._u2_original_train_iteration=Base.train_iteration
        t=Correct();t.step=1000;model=types.SimpleNamespace(strategy=strategy,training=False); modes=[]
        def train():model.training=True;modes.append(t.step)
        t.pipeline=types.SimpleNamespace(model=model,train=train);t.callbacks=[];t.mode_steps=modes
        class Callback:
            def run_callback_at_location(self,step,location):
                if t.step!=step or not model.training:raise AssertionError('trainer step/mode not synchronized')
                if fire and step==1100 and location=='after':strategy._grow_gs(None,None,None,step)
        t.callbacks=[Callback()]
        c=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='s',snapshot_sha='h',row={'arm':'N','task_id':'U2-t02-42-0-N'})
        kw=dict(release=None,task_dir='task',owner_sha256='h',slurm_id='1',callback_type=object,before_location='before',after_location='after',require_feature_gradient=False)
        return c,t,kw,calls
    def test_photo_adc_digest_is_bound_to_projected_tensor(self):
        projected=object();capture=types.SimpleNamespace(projected=projected,use_absgrad=True,photo_scaled='photo');adapter=types.SimpleNamespace(pending=(1,2,projected,capture));model=types.SimpleNamespace(info={'means2d':projected});primitive=types.SimpleNamespace(state_digest=lambda x:'digest:'+x)
        self.assertEqual(b.photo_adc_digest(adapter,model,primitive),'digest:photo')
        model.info['means2d']=object()
        with self.assertRaises(RuntimeError):b.photo_adc_digest(adapter,model,primitive)
        adapter.pending=None
        with self.assertRaises(RuntimeError):b.photo_adc_digest(adapter,model,primitive)
    def test_100_step_event_and_reuse_refusal(self):
        c,t,kw,calls=self.build(True)
        with patch.object(b,'authorize_correctness'),patch.object(b,'load_state_primitives',return_value=types.SimpleNamespace(state_digest=lambda x:'d'*64)),patch.object(b,'capture_boundary',return_value={'verified':'mock'}),patch.object(b,'capture_adc_consumption',return_value=contextlib.nullcontext({'absgrad':'sample'})),patch.object(b,'verify_snapshot'),patch.object(b,'_require_setup'),patch.object(b,'failure_sink',return_value=lambda e:None),patch.object(b,'automatic_guarded_recording',return_value=contextlib.nullcontext({'donor':False,'tape':None})),patch.object(b,'lineage_scope',return_value=contextlib.nullcontext(types.SimpleNamespace(boundary=lambda:None,pre_event=lambda p:{'lineage':'synthetic'},observation_scope=lambda obs:contextlib.nullcontext()))),patch.object(b,'observe_parents',return_value=contextlib.nullcontext({'fake':True})),patch.object(b,'canonical_masks',return_value={'clone':'mask','split':'mask'}):
            out=b.run(c,t,FrozenSchedule(1001,1100,1100),**kw)
            self.assertEqual(calls,list(range(1001,1101)));self.assertEqual(t.mode_steps,list(range(1001,1101)));self.assertEqual(out['first_step_diagnostic']['adc_absgrad_sha256'],'d'*64);self.assertTrue(out['growth_callback_observed']);self.assertEqual(out['lineage_comparison'],'UNVERIFIED')
            with self.assertRaises(b.NotReleased):b.run(c,t,FrozenSchedule(1001,1100,1100),**kw)
    def test_missing_growth_fails_and_marks(self):
        c,t,kw,calls=self.build(False);errors=[]
        with patch.object(b,'authorize_correctness'),patch.object(b,'load_state_primitives',return_value=types.SimpleNamespace(state_digest=lambda x:'d'*64)),patch.object(b,'capture_boundary',return_value={'verified':'mock'}),patch.object(b,'capture_adc_consumption',return_value=contextlib.nullcontext({'absgrad':'sample'})),patch.object(b,'verify_snapshot'),patch.object(b,'_require_setup'),patch.object(b,'failure_sink',return_value=lambda e:errors.append(type(e).__name__)),patch.object(b,'automatic_guarded_recording',return_value=contextlib.nullcontext({'donor':False,'tape':None})),patch.object(b,'lineage_scope',return_value=contextlib.nullcontext(types.SimpleNamespace(boundary=lambda:None,pre_event=lambda p:{'lineage':'synthetic'},observation_scope=lambda obs:contextlib.nullcontext()))),patch.object(b,'observe_parents',return_value=contextlib.nullcontext({'fake':True})),patch.object(b,'canonical_masks',return_value={'clone':'mask','split':'mask'}):
            with self.assertRaises(ScheduleRefused):b.run(c,t,FrozenSchedule(1001,1100,1100),**kw)
        self.assertTrue(t._u2_probe_discarded);self.assertEqual(errors,['ScheduleRefused'])
if __name__=='__main__':unittest.main()
