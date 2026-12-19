"""B3 half-shift + teacher + route + resource CPU fixture, never launches."""
from collections import defaultdict
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation as L

HERE=Path(__file__).resolve().parent;BASE=HERE.parent
SOURCE=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
HALF=BASE/'b1_b3_half_shift_20261107_v1'; RESOURCE=BASE/'b1_b3_resource_guard_20261107_v1'; ROUTE=BASE/'b1_route_contract_v1'
for root in (SOURCE,HALF,RESOURCE,ROUTE):sys.path.insert(0,str(root))
from fsgr.feature_steered_strategy import make_feature_steered_strategy
from half_shift_binding import TrainMapBinding
from map_training import install_map_training, install_map_adc_guard
import resource_guard as resource
from check_synthetic import FakeRaster
from check_teacher_guard import Model as TeacherModel, rng, restore, digest
from route_adapter import CandidateRouteAdapter
from teacher_data_guard import install_teacher_data_guard

spec=importlib.util.spec_from_file_location('b3_priority_test',SOURCE/'fsgr/research/attention_priority.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);priority_fn=module.attention_error_priority
PINNED={HALF/'half_shift_binding.py':'aad734c5e531e5b54be71657cd3afc6d2d69fd2885c6f0fbb7d26af5cd9081a4',
        HALF/'map_training.py':'befcebcfa75e4a613d3fe8b05123aaf19ed96f32513427a3437ceec05c21c5c7',
        RESOURCE/'resource_guard.py':'a8d0497408d92c52815bfdfdbe32657bd10b85df94b4d33068b2d057df1608f3',
        ROUTE/'route_adapter.py':'6eb7f94946a6d95f7358606952d0a06f830d68b587af3df32cfd928bb66a1335',
        ROUTE/'route_contract.py':'f7eb2ab51a1102eb3ccefd0d82c4765ef924cb1ecd7a8c5d7725380ec50a216c',
        ROUTE/'teacher_data_guard.py':'87c843ed4fe2e91d804fc95e9d27c648d3a842eaf5f3c4b1bfe3566c8d5044e0',
        ROUTE/'check_teacher_guard.py':'b44c9b6c7b99b672c2609b3270d058fb6b2ebdc826e0aefc46bd081d520cadd0',
        ROUTE/'check_synthetic.py':'1e9e6b0a308a7763cae1ff702e69cc9039e5a963204c0764372a4a4c58318b25',
        SOURCE/'fsgr/research/attention_priority.py':'65d62b8a4f69ef5ed9c14b5291260c05e3347dd77c67e4cb84c8444fc35f0410'}


class Model(TeacherModel):
    def __init__(self):
        super().__init__()
        self.config.max_gaussians=0
        self.strategy=make_feature_steered_strategy(saliency_lambda=.25,max_gaussians=0,
            absgrad=True,refine_start_iter=500,refine_stop_iter=15000,refine_every=100,
            reset_every=3000,pause_refine_after_reset=200,grow_grad2d=.1,grow_scale3d=.1,
            prune_opa=.01,prune_scale3d=100.,refine_scale2d_stop_iter=0)
        self.gauss_params={'means':torch.nn.Parameter(torch.arange(9.).reshape(3,3)),
            'scales':torch.nn.Parameter(torch.tensor([[-3.,-3.,-3.],[0.,0.,0.],[-3.,-3.,-3.]])),
            'opacities':torch.nn.Parameter(torch.tensor([[0.],[0.],[-10.]])),
            'quats':torch.nn.Parameter(torch.tensor([[1.,0.,0.,0.]]*3))}
        self.optimizers={k:torch.optim.Adam([v],lr=.001) for k,v in self.gauss_params.items()}
        self.strategy_state={'grad2d':torch.zeros(3),'count':torch.zeros(3),'scene_scale':1.,
                             'saliency_sum':None,'saliency_count':None}
        self.param=torch.zeros((1,3,2),requires_grad=True);self.step=1100;self.seen=None

    def get_outputs(self,camera):
        projected=self.param*1;projected.retain_grad()
        self.info={'width':2,'height':2,'n_cameras':1,'radii':torch.ones(1,3),
                   'gaussian_ids':torch.arange(3),'means2d':projected}
        raw=FakeRaster.apply(projected).reshape(-1)
        return {'rgb':torch.cat([raw,raw]).reshape(2,2,3),'background':torch.zeros(3)}

    def get_loss_dict(self,outputs,batch,metrics_dict=None):
        result=super().get_loss_dict(outputs,batch,metrics_dict)
        result['main_loss']=((outputs['rgb']-batch['image'])**2).mean()
        return result

    def step_post_backward(self,step):
        self.seen={'map':self.info['saliency_map'].clone(),
                   'absgrad':self.info['means2d'].absgrad.clone()}
        self.strategy.step_post_backward(self.gauss_params,self.optimizers,self.strategy_state,step,self.info,packed=False)


class CompositionTest(unittest.TestCase):
    def setUp(self):
        for path,expected in PINNED.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),expected)
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        path=Path(self.temp.name)/'a.npz';aligned=np.array([[0.,.25],[.75,1.]],dtype=np.float32)
        np.savez_compressed(path,aligned=aligned,shifted=np.roll(aligned,1,0))
        self.binding=TrainMapBinding(['a'],{'a':{'path':str(path),
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}},
            spatial_policy='full_frame_resize_bilinear_align_corners_false')
        self.camera=NS(metadata={'cam_idx':0})
        self.batch={'image_idx':0,'image':torch.tensor([[[.1,.2,.3],[.4,.5,.6]],[[.7,.8,.9],[.3,.5,.7]]])}

    def setup_run(self,arm,condition):
        torch.manual_seed(123)
        model=Model()
        def before(step):model.step=step
        callback=TrainingCallback([L.AFTER_TRAIN_ITERATION],model.step_post_backward)
        trainer=NS(pipeline=NS(model=model,datamanager=NS(train_dataset=NS(image_filenames=['/training/a.png']))),
                   callbacks=[TrainingCallback([L.BEFORE_TRAIN_ITERATION],before),callback],
                   optimizers=NS(parameters={'means':object()}),gradient_accumulation_steps=defaultdict(lambda:1),
                   grad_scaler=NS(get_scale=lambda:1.))
        install_teacher_data_guard(trainer,arm,dict(train_stems=['a'],teacher_checkpoint='teacher',feature_cache_dir='cache'),
                                   rng_state=rng,restore_rng=restore,state_digest=digest)
        state,unmap=install_map_training(model,self.binding,condition,priority_fn,
                                        geometry_guard=lambda *_:True,strategy_guard=lambda *_:True)
        return model,trainer,state,unmap

    def test_all_arms_conditions_reach_real_feature_strategy_callback(self):
        results={}
        for condition in ('aligned','shifted'):
            for arm in ('C00','C10','C01','C11','CS'):
                model,trainer,state,unmap=self.setup_run(arm,condition);events=[];aborts=[]
                task=f'B3_t02_s42_r0_{arm}_{condition}_splatfacto_vggt'
                with patch.object(resource,'LIMIT',100):
                    with resource.guarded_callbacks(trainer,task_id=task,abort_sink=aborts.append,event_sink=events.append):
                        adapter=CandidateRouteAdapter(trainer,arm,L.AFTER_TRAIN_ITERATION).install()
                        unguard=install_map_adc_guard(model,state,adapter)
                        for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.BEFORE_TRAIN_ITERATION)
                        output=model.get_outputs(self.camera);before=rng();losses=model.get_loss_dict(output,self.batch)
                        self.assertTrue(torch.equal(before,rng()))
                        expected=model.info['saliency_map'].clone()
                        sum(losses.values()).backward()
                        for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.AFTER_TRAIN_ITERATION)
                        self.assertTrue(torch.equal(model.seen['map'],expected))
                        self.assertTrue(any(e['status']=='BEFORE_OPERATION' for e in events))
                        self.assertEqual([e['operation'] for e in events if e['status']=='BOUNDARY'],
                                         ['before_iteration','before_adc','after_adc'])
                        self.assertIsNone(state['ready']);self.assertIsNone(adapter.pending)
                        results[(condition,arm)]=(model.param.grad.clone(),model.seen['absgrad'].clone(),expected)
                        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model._vggt.parameters()))
                        unguard();adapter.uninstall()
                unmap();self.assertEqual(aborts,[])
            for a,b in [('C00','C01'),('C10','C11'),('C10','CS')]:
                self.assertTrue(torch.equal(results[(condition,a)][0],results[(condition,b)][0]))
            for a,b in [('C00','C10'),('C01','C11')]:
                self.assertTrue(torch.equal(results[(condition,a)][1],results[(condition,b)][1]))
        self.assertFalse(torch.equal(results[('aligned','C10')][2],results[('shifted','C10')][2]))

    def test_replaced_mutated_stale_map_and_second_forward_fail(self):
        for change in ('replace','mutate','step','forward'):
            model,trainer,state,unmap=self.setup_run('C10','shifted')
            with patch.object(resource,'LIMIT',100):
                with resource.guarded_callbacks(trainer,task_id='B3_t02_s42_r0_C10_shifted_splatfacto_vggt',
                                                abort_sink=lambda _:None,event_sink=lambda _:None):
                    adapter=CandidateRouteAdapter(trainer,'C10',L.AFTER_TRAIN_ITERATION).install()
                    install_map_adc_guard(model,state,adapter)
                    out=model.get_outputs(self.camera);losses=model.get_loss_dict(out,self.batch);sum(losses.values()).backward()
                    if change=='replace':model.info['saliency_map']=model.info['saliency_map'].clone()
                    elif change=='mutate':model.info['saliency_map'].add_(1)
                    elif change=='step':model.step=1101
                    else:
                        with self.assertRaisesRegex(RuntimeError,'previous map priority'):
                            model.get_outputs(self.camera)
                    if change!='forward':
                        with self.assertRaises(RuntimeError):
                            next(cb for cb in trainer.callbacks if cb.func.__name__=='guarded_adc').func(step=1100)
                        self.assertIsNone(model.seen)

    def test_resource_abort_in_composed_half_shift_path(self):
        model,trainer,state,unmap=self.setup_run('C10','shifted');aborts=[]
        with patch.object(resource,'LIMIT',3):
            with self.assertRaises(resource.ResourceAbort):
                with resource.guarded_callbacks(trainer,task_id='B3_t02_s42_r0_C10_shifted_splatfacto_vggt',
                                                abort_sink=aborts.append,event_sink=lambda _:None):
                    adapter=CandidateRouteAdapter(trainer,'C10',L.AFTER_TRAIN_ITERATION).install()
                    install_map_adc_guard(model,state,adapter)
                    for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.BEFORE_TRAIN_ITERATION)
                    out=model.get_outputs(self.camera);losses=model.get_loss_dict(out,self.batch);sum(losses.values()).backward()
                    for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.AFTER_TRAIN_ITERATION)
        self.assertEqual(len(model.gauss_params['means']),3)
        self.assertEqual(len(aborts),1)
        self.assertEqual(aborts[0]['status'],'RESOURCE_ABORT')
        self.assertFalse(aborts[0]['algorithmic_count_cap'])


if __name__=='__main__':unittest.main()
