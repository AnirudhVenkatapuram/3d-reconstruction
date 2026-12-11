from collections import defaultdict
from dataclasses import fields
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
import torch
from gsplat.strategy.default import DefaultStrategy
from nerfstudio.engine.callbacks import TrainingCallback,TrainingCallbackLocation as L
import driver

BASE=Path(__file__).resolve().parent.parent
SOURCE=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1/source/python')
for path in (SOURCE,BASE/'b1_b3_half_shift_20261107_v1',BASE/'b1_b3_resource_guard_20261107_v1',
             BASE/'b1_route_contract_v1',BASE/'b1_teacher_binding_20261107_v1'):
    sys.path.insert(0,str(path))
from fsgr.feature_steered_strategy import make_feature_steered_strategy
from fsgr.research.attention_priority import attention_error_priority
from half_shift_binding import TrainMapBinding
from map_training import install_map_training,install_map_adc_guard
from runtime_binding import bound_training_inputs
from catalog import stat_signature,sha
from check_teacher_guard import Model as TeacherModel,rng,restore,digest
from check_synthetic import FakeRaster
from teacher_data_guard import install_teacher_data_guard
from route_adapter import CandidateRouteAdapter

resource_path=BASE/'b1_b3_resource_guard_20261107_v1/resource_guard.py'
resource_spec=importlib.util.spec_from_file_location('b3_resource_guard_fixture',resource_path)
resource_module=importlib.util.module_from_spec(resource_spec);resource_spec.loader.exec_module(resource_module)
guarded_callbacks=resource_module.guarded_callbacks


class Cache:
    def __init__(self,root,path):self.root=root;self.entry=NS(stem='a',npz_path=path);self._entries={'a':self.entry}
    def entries(self):return [self.entry]
    def __contains__(self,stem):return stem=='a'


class Model(TeacherModel):
    def __init__(self,root):
        super().__init__();self.config.vggt_checkpoint=str(root/'teacher');self.config.feature_cache_dir=str(root/'cache')
        self.config.max_gaussians=0;self.config.camera_optimizer=NS(mode='off')
        self._feature_cache=Cache(root/'cache',root/'cache/a.npz');self._idx_to_stem={0:'a'}
        self.strategy=DefaultStrategy(absgrad=True,refine_start_iter=500,refine_stop_iter=15000,
            refine_every=100,reset_every=3000,pause_refine_after_reset=200,grow_grad2d=.1,
            grow_scale3d=.1,prune_opa=.01,prune_scale3d=100.,refine_scale2d_stop_iter=0)
        self.gauss_params={'means':torch.nn.Parameter(torch.arange(9.).reshape(3,3)),
           'scales':torch.nn.Parameter(torch.tensor([[-3.,-3.,-3.],[0.,0.,0.],[-3.,-3.,-3.]])),
           'opacities':torch.nn.Parameter(torch.tensor([[0.],[0.],[-10.]])),
           'quats':torch.nn.Parameter(torch.tensor([[1.,0.,0.,0.]]*3))}
        self.optimizers={k:torch.optim.Adam([v],lr=.001) for k,v in self.gauss_params.items()}
        self.strategy_state={'grad2d':torch.zeros(3),'count':torch.zeros(3),'scene_scale':1.}
        self.param=torch.zeros((1,3,2),requires_grad=True);self.step=1100;self.seen=None
    def _lookup_guide(self,idx):return NS(tokens=torch.ones(2,3)),'a'
    def _downscale_if_required(self,image):return image
    def get_outputs(self,camera):
        self._last_guide,self._last_stem=self._lookup_guide(0)
        projected=self.param*1;projected.retain_grad()
        self.info={'width':2,'height':2,'n_cameras':1,'radii':torch.ones(1,3),
                   'gaussian_ids':torch.arange(3),'means2d':projected}
        raw=FakeRaster.apply(projected).reshape(-1)
        return {'rgb':torch.cat([raw,raw]).reshape(2,2,3),'background':torch.zeros(3)}
    def get_loss_dict(self,outputs,batch,metrics_dict=None):
        losses=super().get_loss_dict(outputs,batch,metrics_dict)
        losses['main_loss']=((outputs['rgb']-batch['image'])**2).mean();return losses
    def step_post_backward(self,step):
        self.seen={'map':self.info['saliency_map'].clone(),'absgrad':self.info['means2d'].absgrad.clone()}
        self.strategy.step_post_backward(self.gauss_params,self.optimizers,self.strategy_state,step,self.info,packed=False)


class Camera:
    height=2;width=2;metadata={'cam_idx':0};distortion_params=torch.zeros(6)
    def get_intrinsics_matrices(self):return torch.eye(3)[None]


def fixture(root):
    for d in ('image','cache','teacher'): (root/d).mkdir()
    for p,data in [('image/a.png',b'image'),('cache/a.npz',b'guide'),
                   ('teacher/config.json',b'config'),('teacher/model.safetensors',b'weights')]:
        (root/p).write_bytes(data)
    item={'image':stat_signature(root/'image/a.png'),'image_sha256_from_audit':sha(root/'image/a.png'),
          'guide':stat_signature(root/'cache/a.npz'),'guide_sha256_from_audit':sha(root/'cache/a.npz'),'tokens_shape':[2,3]}
    teacher={name:{'file':stat_signature(root/'teacher'/name),'sha256_from_audit':sha(root/'teacher'/name)}
             for name in ('config.json','model.safetensors')}
    catalog={'schema':'B2_BINDING_CATALOG_DRAFT_V1','scene':'t02','new_input_bytes_rehashed':True,
             'byte_rehash_job_id':'123','byte_rehash_source_catalog_sha256':'a'*64,
             'train':{'a':item},'heldout_stems':['b'],'cache_dir':str((root/'cache').resolve()),
             'teacher_snapshot':str((root/'teacher').resolve()),'teacher_files':teacher}
    model=Model(root)
    def before(step):model.step=step
    trainer=NS(pipeline=NS(model=model,datamanager=NS(train_dataset=NS(image_filenames=[root/'image/a.png']))),
       callbacks=[TrainingCallback([L.BEFORE_TRAIN_ITERATION],before),TrainingCallback([L.AFTER_TRAIN_ITERATION],model.step_post_backward)],
       optimizers=NS(parameters={'means':object()}),gradient_accumulation_steps=defaultdict(lambda:1),grad_scaler=NS(get_scale=lambda:1.))
    path=root/'a.npz';a=np.array([[0.,.25],[.75,1.]],dtype=np.float32)
    np.savez_compressed(path,aligned=a,shifted=np.roll(a,1,0))
    binding=TrainMapBinding(['a'],{'a':{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}},
                            spatial_policy=driver.POLICY)
    geometry={'status':'FROZEN','capture':'t02','spatial_policy':driver.POLICY,'crop_policy':'full_frame',
              'distortion_policy':'already_undistorted','intrinsics_atol':0,
              'views':{'a':{'height':2,'width':2,'intrinsics':torch.eye(3).tolist()}}}
    sources={'train_stems':['a'],'teacher_checkpoint':str(root/'teacher'),'feature_cache_dir':str(root/'cache')}
    deps={'default_class':DefaultStrategy,'feature_factory':make_feature_steered_strategy,
       'bound_training_inputs':bound_training_inputs,'teacher_guard':install_teacher_data_guard,
       'rng_state':rng,'restore_rng':restore,'state_digest':digest,'map_training':install_map_training,
       'priority':attention_error_priority,'resource_guard':guarded_callbacks,'route_adapter':CandidateRouteAdapter,
       'after':L.AFTER_TRAIN_ITERATION,'map_adc_guard':install_map_adc_guard}
    return model,trainer,catalog,binding,geometry,sources,deps


def fake_restored(task):
    row=next(r for r in json.loads(driver.B3_DRAFT.read_text())['rows'] if r['task_id']==task)
    prefix=row['prefix_metadata']
    return {'component_digests_verified':True,'first_rgb_verified':True,'first_photo_loss_verified':True,
            'metadata_sha256':prefix['metadata_sha256'],'checkpoint_sha256':prefix['checkpoint_sha256_recorded'],
            'sidecar_sha256':prefix['sidecar_sha256_recorded']}


class DriverTests(unittest.TestCase):
    def test_fake_b2_constructor_contract_is_blocked_and_cs_maps_to_c11(self):
        seen=[]
        def fake(capture,seed,arm):
            seen.append((capture,seed,arm));cls=type('Blocked',(),{})
            config=NS(_target=cls,pipeline=NS(model=NS(max_gaussians=0,densify_saliency_lambda=0)))
            return config,cls,None,{'trainer_setup':False,'restore_run':False,'scientific_fit':False,
                                    'hard_block_tests':['setup','train_iteration','train']}
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':''}):
            cfg,_,_,receipt=driver.prepare_config('t02',42,'CS','shifted',constructor=fake)
        self.assertEqual(seen,[('t02',42,'C11')]);self.assertEqual(receipt['b3_route_arm'],'CS')
        self.assertFalse(receipt['release_authority'])
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):driver.open_runtime_scope()

    def test_missing_locks_and_geometry_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'lock.json';p.write_text('{}')
            with self.assertRaises(ValueError):driver.check_frozen_locks(p,'0'*64,task_id='x')
            p.write_text(json.dumps({'phase':'B3','status':'FROZEN','task_id':'x','b1_pass':True,
                'b2_complete_and_b3_open':True,'cpu_correctness_prepared':True}))
            with self.assertRaisesRegex(ValueError,'source_hash'):
                driver.check_frozen_locks(p,driver.sha(p),task_id='x')
            root=Path(tmp)/'f';root.mkdir();model,trainer,catalog,binding,geometry,sources,deps=fixture(root)
            with self.assertRaises(ValueError):driver.make_geometry_guard(model,['a'],{})
            bad=dict(geometry,crop_policy='unsupported_crop')
            with self.assertRaises(ValueError):driver.make_geometry_guard(model,['a'],bad)
            guard=driver.make_geometry_guard(model,['a'],geometry);batch={'image_idx':0,'image':torch.zeros(2,2,3)}
            self.assertTrue(guard(Camera(),{'rgb':torch.zeros(2,2,3)},batch))
            wrong=Camera();wrong.width=3
            with self.assertRaisesRegex(RuntimeError,'dimensions'):guard(wrong,{'rgb':torch.zeros(2,2,3)},batch)
            wrong=Camera();wrong.distortion_params=torch.ones(6)
            with self.assertRaisesRegex(RuntimeError,'distortion'):guard(wrong,{'rgb':torch.zeros(2,2,3)},batch)

    def test_teacher_half_map_resource_and_cs_callback_compose_on_fake_trainer(self):
        for condition in ('aligned','shifted'):
            with self.subTest(condition=condition),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);model,trainer,catalog,binding,geometry,sources,deps=fixture(root)
                events=[];aborts=[];cleanup=[];task=f'B3_t02_s42_r0_CS_{condition}_splatfacto_vggt'
                before=fake_restored(task)
                with driver._compose_candidate(trainer,task_id=task,arm='CS',condition=condition,restored=before,
                      geometry=geometry,ordered_stems=['a'],catalog=catalog,cache_class=Cache,teacher_class=torch.nn.Linear,
                      teacher_sources=sources,binding=binding,deps=deps,sinks={'abort':aborts.append,'event':events.append,'cleanup':cleanup.append}) as receipt:
                    for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.BEFORE_TRAIN_ITERATION)
                    output=model.get_outputs(Camera());batch={'image_idx':0,'image':torch.tensor([[[.1,.2,.3],[.4,.5,.6]],[[.7,.8,.9],[.3,.5,.7]]])}
                    loss=model.get_loss_dict(output,batch);priority=model.info['saliency_map'].clone();sum(loss.values()).backward()
                    for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.AFTER_TRAIN_ITERATION)
                    self.assertTrue(torch.equal(model.seen['map'],priority))
                    self.assertTrue(any(e['status']=='BEFORE_OPERATION' for e in events))
                    self.assertIsNone(receipt['map_state']['ready']);self.assertIsNone(receipt['route'].pending)
                self.assertEqual(aborts,[]);self.assertEqual(cleanup,[])

    def test_missing_restore_or_teacher_byte_audit_refused_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            model,trainer,catalog,binding,geometry,sources,deps=fixture(Path(tmp))
            common=dict(task_id='B3_t02_s42_r0_CS_aligned_splatfacto_vggt',arm='CS',condition='aligned',
                geometry=geometry,ordered_stems=['a'],catalog=catalog,cache_class=Cache,teacher_class=torch.nn.Linear,
                teacher_sources=sources,binding=binding,deps=deps,sinks={'abort':lambda _:None,'event':lambda _:None,'cleanup':lambda _:None})
            with self.assertRaisesRegex(RuntimeError,'restore receipt'):
                with driver._compose_candidate(trainer,restored={},**common):pass
            good=fake_restored(common['task_id'])
            mismatch=dict(good,metadata_sha256='0'*64)
            with self.assertRaisesRegex(RuntimeError,'prefix hashes'):
                with driver._compose_candidate(trainer,restored=mismatch,**common):pass
            other=dict(common,arm='C10')
            with self.assertRaisesRegex(RuntimeError,'task, arm'):
                with driver._compose_candidate(trainer,restored=good,**other):pass
            catalog['new_input_bytes_rehashed']=False
            with self.assertRaisesRegex(RuntimeError,'byte-audit'):
                with driver._compose_candidate(trainer,restored=good,**common):pass
            self.assertIs(type(model.strategy),DefaultStrategy)

    def test_resource_abort_is_not_masked_by_pending_map_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            model,trainer,catalog,binding,geometry,sources,deps=fixture(Path(tmp));aborts=[];cleanup=[]
            task='B3_t02_s42_r0_CS_shifted_splatfacto_vggt'
            restored=fake_restored(task)
            with patch.object(resource_module,'LIMIT',3):
                with self.assertRaises(resource_module.ResourceAbort):
                    with driver._compose_candidate(trainer,task_id=task,arm='CS',condition='shifted',restored=restored,
                          geometry=geometry,ordered_stems=['a'],catalog=catalog,cache_class=Cache,teacher_class=torch.nn.Linear,
                          teacher_sources=sources,binding=binding,deps=deps,sinks={'abort':aborts.append,
                          'event':lambda _:None,'cleanup':cleanup.append}):
                        for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.BEFORE_TRAIN_ITERATION)
                        output=model.get_outputs(Camera());batch={'image_idx':0,'image':torch.tensor([[[.1,.2,.3],[.4,.5,.6]],[[.7,.8,.9],[.3,.5,.7]]])}
                        losses=model.get_loss_dict(output,batch);sum(losses.values()).backward()
                        for cb in trainer.callbacks:cb.run_callback_at_location(1100,location=L.AFTER_TRAIN_ITERATION)
            self.assertEqual(len(model.gauss_params['means']),3)
            self.assertEqual(len(aborts),1)
            self.assertTrue(any(x['operation']=='map_adc_uninstall' for x in cleanup))


if __name__=='__main__':unittest.main()
