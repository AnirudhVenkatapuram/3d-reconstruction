import contextlib,hashlib,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from real_prefix_restore import make_real_prefix_verifier
from eight_arm_worker import bind_nz_candidate
from worker_skeleton import NotReleased

def digest(x):
    if isinstance(x,dict):return 'lossdict'
    if isinstance(x,Camera):return 'camera'
    return str(x)
class Camera:
    metadata={'cam_idx':0}
class Native:
    def get_outputs(self,camera):return {'rgb':'rgb-value'}
    def get_loss_dict(self,outputs,batch,metrics_dict=None):return {'main_loss':'photo-value','scale_reg':'zero'}
class Wrapper(Native):
    def __init__(self):self.config=types.SimpleNamespace(enable_perceptual_loss=False,beta=0.,saliency_weighted_l1=False)
class Pipeline:
    def __init__(self,model):self.model=model;self.datamanager=types.SimpleNamespace(train_dataset=types.SimpleNamespace(image_filenames=['/train/a.png']))
    def train(self):pass
    def get_train_loss_dict(self,step):
        outputs=self.model.get_outputs(Camera());return self.model.get_loss_dict(outputs,{})
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);(self.p/'sidecar.pt').write_bytes(b'side');(self.p/'checkpoint').write_bytes(b'check')
        h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        self.meta=dict(checkpoint=str(self.p/'checkpoint'),checkpoint_sha256=h(self.p/'checkpoint'),sidecar_sha256=h(self.p/'sidecar.pt'),component_digests={'all':'fixed'},first_forward=dict(rgb='rgb-value',camera='camera',stem='a',losses='lossdict'),step=1000,next_step=1001)
        (self.p/'paired_prefix.json').write_text(json.dumps(self.meta));self.restore_count=0
        def restore(t,s):self.restore_count+=1
        self.deps=types.SimpleNamespace(load_sidecar=lambda p:{'rng':'rng'},rebind=lambda t:['means'],restore_sidecar=restore,restore_rng=lambda s:None,component_digests=lambda t:{'all':'fixed'},state_digest=digest,before_location='before',autocast=lambda t:contextlib.nullcontext())
    def tearDown(self):self.tmp.cleanup()
    def trainer(self,model):return types.SimpleNamespace(pipeline=Pipeline(model),callbacks=[])
    def test_real_sequence_checks_full_historical_loss_and_restores(self):
        model=Native();old=model.get_outputs;t=self.trainer(model)
        receipt=make_real_prefix_verifier(self.p,self.deps,expected_meta_sha256=hashlib.sha256((self.p/'paired_prefix.json').read_bytes()).hexdigest())(t)
        self.assertEqual(self.restore_count,2);self.assertEqual(receipt['photo_loss_sha256_new'],'photo-value')
        self.assertEqual(receipt['historical_loss_dict_sha256'],'lossdict');self.assertEqual(model.get_outputs,old)
    def test_unpinned_prefix_metadata_fails(self):
        with self.assertRaises(RuntimeError):make_real_prefix_verifier(self.p,self.deps,expected_meta_sha256='0'*64)
    def test_feature_config_disabled_only_during_native_probe(self):
        class Feature(Wrapper):
            def __init__(self):super().__init__();self.config.enable_perceptual_loss=True;self.config.beta=1e-5
            def get_loss_dict(self,outputs,batch,metrics_dict=None):
                if self.config.enable_perceptual_loss or self.config.beta!=0.:raise RuntimeError('probe was not native')
                return super().get_loss_dict(outputs,batch,metrics_dict)
        m=Feature();make_real_prefix_verifier(self.p,self.deps,expected_meta_sha256=hashlib.sha256((self.p/'paired_prefix.json').read_bytes()).hexdigest())(self.trainer(m))
        self.assertTrue(m.config.enable_perceptual_loss);self.assertEqual(m.config.beta,1e-5)
    def test_loss_mismatch_and_byte_tamper_fail(self):
        self.meta['first_forward']['losses']='wrong';(self.p/'paired_prefix.json').write_text(json.dumps(self.meta))
        verifier=make_real_prefix_verifier(self.p,self.deps,expected_meta_sha256=hashlib.sha256((self.p/'paired_prefix.json').read_bytes()).hexdigest())
        with self.assertRaises(RuntimeError):verifier(self.trainer(Native()))
        self.assertEqual(self.restore_count,2)
        (self.p/'sidecar.pt').write_bytes(b'tampered')
        with self.assertRaises(RuntimeError):verifier(self.trainer(Native()))
    def test_bind_native_wrapper_and_always_stop(self):
        for arm,klass in [('N',Native),('Z',Wrapper)]:
            class T:
                def setup(self):self.pipeline=Pipeline(klass());self.callbacks=[]
                def train_iteration(self,step):raise AssertionError('not allowed')
            with patch('eight_arm_worker.load_audited_sources',return_value={'ok':True}):
                bind_nz_candidate(T,arm,capture='t02',restore_and_verify=make_real_prefix_verifier(self.p,self.deps,expected_meta_sha256=hashlib.sha256((self.p/'paired_prefix.json').read_bytes()).hexdigest()),native_class=Native,wrapper_class=Wrapper)
                t=T();t.setup()
                with self.assertRaises(NotReleased):t.train_iteration(1001)
    def test_wrong_type_refused_before_probe(self):
        class T:
            def setup(self):self.pipeline=Pipeline(Wrapper());self.callbacks=[]
            def train_iteration(self,step):pass
        with patch('eight_arm_worker.load_audited_sources',return_value={'ok':True}):
            bind_nz_candidate(T,'N',capture='t02',restore_and_verify=make_real_prefix_verifier(self.p,self.deps,expected_meta_sha256=hashlib.sha256((self.p/'paired_prefix.json').read_bytes()).hexdigest()),native_class=Native,wrapper_class=Wrapper)
            with self.assertRaises(RuntimeError):T().setup()
