import hashlib,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from pinned_driver import validate_source_plan,build_driver,launch
from worker_skeleton import NotReleased

class Tests(unittest.TestCase):
    def test_source_pins_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'source').mkdir();(root/'source'/'a').write_text('x')
            plan=root/'PLAN.json';plan.write_text(json.dumps({'source_sha256':{'a':hashlib.sha256(b'x').hexdigest()}}))
            digest=hashlib.sha256(plan.read_bytes()).hexdigest()
            self.assertEqual(validate_source_plan(plan,digest),root/'source')
            (root/'source'/'a').write_text('bad')
            with self.assertRaises(RuntimeError):validate_source_plan(plan,digest)
            with self.assertRaises(RuntimeError):validate_source_plan(plan,'0'*64)
    def test_no_launch_and_exact_task_schema(self):
        with self.assertRaises(NotReleased):launch()
        with self.assertRaises(ValueError):build_driver({},None)
    def test_driver_deepcopies_config_and_does_not_patch_global_trainer(self):
        class Trainer:
            def setup(self):pass
            def train_iteration(self,step):return 1
        config=types.SimpleNamespace(_target=Trainer,pipeline=types.SimpleNamespace(model=object()))
        deps=types.SimpleNamespace(config=config,Trainer=Trainer,wrapper_factory=lambda:None,primitives=None,native_class=object,wrapper_class=object,after='after')
        task={'capture':'t02','arm':'N','prefixdir':'/tmp/prefix','prefix_metadata_sha256':'a'*64}
        src={'attention_dir':'/tmp/attention'}
        def paused(cls,*args,**kwargs):
            def blocked(self,step):raise NotReleased('paused')
            cls.train_iteration=blocked
            return {'original_train_iteration':Trainer.train_iteration}
        with patch('pinned_driver.prepare_audited',return_value=('new_model',{'native':True},src)),patch('pinned_driver.make_real_prefix_verifier',return_value=lambda t:{}),patch('pinned_driver.bind_nz_candidate',side_effect=paused):
            cfg,klass,receipt=build_driver(task,deps)
        self.assertEqual(cfg.pipeline.model,'new_model');self.assertIsNot(cfg,config);self.assertIs(cfg._target,klass)
        self.assertEqual(Trainer().train_iteration(1),1)
        with self.assertRaises(NotReleased):klass().train_iteration(1)
        self.assertEqual(receipt['execution'],'HARD_BLOCKED')
        self.assertIs(klass._u2_original_train_iteration,Trainer.train_iteration)
        correctness=klass._u2_correctness_class
        with self.assertRaises(NotReleased):correctness().train()
        with self.assertRaises(NotReleased):correctness().train_iteration(1)

class StrictPreflightTests(unittest.TestCase):
    def test_missing_source_plan_never_loads_dependencies(self):
        from pinned_driver import build_pinned_driver
        with patch('pinned_driver.load_runtime_dependencies') as load:
            with self.assertRaises(ValueError):build_pinned_driver({'arm':'N'})
            load.assert_not_called()
    def test_bad_source_hash_never_loads_dependencies(self):
        from pinned_driver import build_pinned_driver
        with tempfile.TemporaryDirectory() as d,patch('pinned_driver.load_runtime_dependencies') as load:
            plan=Path(d)/'PLAN.json';plan.write_text('{}')
            task=dict(capture='t02',arm='N',prefixdir='/none',prefix_metadata_sha256='a'*64,source_plan=str(plan),source_plan_sha256='0'*64)
            with self.assertRaises(RuntimeError):build_pinned_driver(task)
            load.assert_not_called()
