import contextlib,types,unittest
from unittest.mock import patch
import torch
from nerfstudio.engine.callbacks import TrainingCallback,TrainingCallbackLocation as L
from gsplat.strategy.default import DefaultStrategy
import bounded_correctness as b
from refinement_schedule import FrozenSchedule

class Tests(unittest.TestCase):
    def test_before_iteration_after_real_strategy_growth_and_capture(self):
        strategy=DefaultStrategy(absgrad=True,refine_start_iter=500,refine_stop_iter=15000,refine_every=100,reset_every=3000,pause_refine_after_reset=200,grow_grad2d=.1,grow_scale3d=.1,prune_opa=.01,prune_scale3d=100.,refine_scale2d_stop_iter=0)
        params={'means':torch.nn.Parameter(torch.arange(9.).reshape(3,3)),'scales':torch.nn.Parameter(torch.full((3,3),-3.)),'opacities':torch.nn.Parameter(torch.zeros(3,1))}
        optim={k:torch.optim.Adam([v],lr=.001) for k,v in params.items()}
        state={'grad2d':torch.zeros(3),'count':torch.zeros(3),'scene_scale':1.}
        projected=torch.zeros(1,3,2,requires_grad=True);projected.absgrad=torch.ones(1,3,2)
        info={'width':2,'height':2,'n_cameras':1,'radii':torch.ones(1,3),'gaussian_ids':torch.arange(3),'means2d':projected}
        model=types.SimpleNamespace(strategy=strategy,gauss_params=params,strategy_state=state,step=1000)
        events=[]
        class Base:
            def train_iteration(self,step):events.append(('iteration',step))
        class Paused(Base):pass
        class Correct(Paused):pass
        Paused._u2_correctness_class=Correct;Paused._u2_original_train_iteration=Base.train_iteration
        t=Correct();t.pipeline=types.SimpleNamespace(model=model)
        t._u2_restored_receipt={k:'a'*64 for k in ('checkpoint_sha256','sidecar_sha256','metadata_sha256')}
        t._u2_restored_receipt.update(component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True)
        def before(step):model.step=step;events.append(('before',step))
        def after(step):events.append(('after',step));strategy.step_post_backward(params,optim,state,step,info,packed=False)
        t.callbacks=[TrainingCallback([L.BEFORE_TRAIN_ITERATION],before),TrainingCallback([L.AFTER_TRAIN_ITERATION],after)]
        candidate=types.SimpleNamespace(trainer_class=Paused,snapshot_dir='s',snapshot_sha='b'*64,row={'arm':'N','task_id':'U2-t02-42-0-N'})
        keys=('pipeline','optimizers','schedulers','scaler','strategy','camera_queue','camera_sampler','train_cameras','rng')
        primitive=types.SimpleNamespace(component_digests=lambda _:{k:'c'*64 for k in keys},state_digest=lambda _: 'd'*64)
        kw=dict(release=None,task_dir='task',owner_sha256='h',slurm_id='1',callback_type=TrainingCallback,before_location=L.BEFORE_TRAIN_ITERATION,after_location=L.AFTER_TRAIN_ITERATION,require_feature_gradient=False)
        with patch.object(b,'authorize_correctness'),patch.object(b,'verify_snapshot'),patch.object(b,'_require_setup'),patch.object(b,'load_state_primitives',return_value=primitive),patch.object(b,'failure_sink',return_value=lambda e:None),patch.object(b,'automatic_guarded_recording',return_value=contextlib.nullcontext()):
            receipt=b.run(candidate,t,FrozenSchedule(1001,1100,1100),**kw)
        self.assertEqual(events[:3],[('before',1001),('iteration',1001),('after',1001)])
        self.assertEqual(events[-3:],[('before',1100),('iteration',1100),('after',1100)])
        self.assertEqual(int(receipt['parent_masks']['clone'].sum()),3)
        self.assertEqual(receipt['pre_event']['field_sha256'],'c'*64)
        self.assertEqual(receipt['lineage_comparison'],'UNVERIFIED')
if __name__=='__main__':unittest.main()
