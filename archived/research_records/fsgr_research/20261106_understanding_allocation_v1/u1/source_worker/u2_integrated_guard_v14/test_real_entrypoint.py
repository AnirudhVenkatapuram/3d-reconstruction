import os,tempfile,types,unittest
from pathlib import Path
from collections import defaultdict
from pinned_driver import validate_source_plan,load_runtime_dependencies,build_driver
from cpu_entrypoint import instantiate_cpu_guarded
from worker_skeleton import NotReleased
from adapter import RoutedAdapter

ROOT=Path('/scratch/qzf7nj/wriva/fsgr_research/20261101_t02_paired_growth_attribution_v1')
PLAN_SHA='73134e36e68a0a82842002f2a5e444b760c88a96a2110fc81976880f0bedef5b'
META_SHA='1b3fd659e0b3640442038cedf0db2359587cc9999f4262bc6b5105987af65b68'

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('run only with CUDA hidden')
        cls.deps=load_runtime_dependencies(validate_source_plan(ROOT/'PLAN.json',PLAN_SHA))
    def test_real_config_constructs_paused_trainer_without_setup(self):
        for arm in ('N','F'):
            task=dict(capture='t02',arm=arm,prefixdir=str(ROOT/'prefixes/seed42'),prefix_metadata_sha256=META_SHA)
            cfg,klass,_=build_driver(task,self.deps)
            with tempfile.TemporaryDirectory() as d:
                cfg.machine.device_type='cpu';cfg.output_dir=Path(d);cfg.timestamp='fixed';cfg.experiment_name='guarded_cpu';trainer=instantiate_cpu_guarded(cfg,klass)
                self.assertFalse(hasattr(trainer,'pipeline'))
                with self.assertRaises(NotReleased):trainer.train_iteration(1001)
    def test_real_training_callback_is_replaced_and_fails_without_capture(self):
        from nerfstudio.engine.callbacks import TrainingCallback,TrainingCallbackLocation
        class M:
            def __init__(self):
                self.strategy=types.SimpleNamespace(absgrad=True,key_for_gradient='means2d');self.config=types.SimpleNamespace(enable_perceptual_loss=True,beta=1e-5)
            def step_post_backward(self,step):raise AssertionError('original must not run')
            def get_loss_dict(self,outputs,batch,metrics_dict=None):return {}
        m=M();cb=TrainingCallback([TrainingCallbackLocation.AFTER_TRAIN_ITERATION],m.step_post_backward)
        t=types.SimpleNamespace(pipeline=types.SimpleNamespace(model=m),callbacks=[cb],gradient_accumulation_steps=defaultdict(lambda:1),optimizers=types.SimpleNamespace(parameters={'means':object()}),grad_scaler=types.SimpleNamespace(get_scale=lambda:1.))
        RoutedAdapter(t,'R',TrainingCallbackLocation.AFTER_TRAIN_ITERATION).install()
        cb.run_callback_at_location(1001,TrainingCallbackLocation.BEFORE_TRAIN_ITERATION)
        with self.assertRaises(RuntimeError):cb.run_callback_at_location(1001,TrainingCallbackLocation.AFTER_TRAIN_ITERATION)
