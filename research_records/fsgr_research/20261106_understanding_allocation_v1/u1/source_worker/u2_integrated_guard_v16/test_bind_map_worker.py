import types,unittest
from unittest.mock import patch
from eight_arm_worker import bind_map_candidate
from worker_skeleton import NotReleased

def make_trainer():
    class T:
        def setup(self):self.pipeline=types.SimpleNamespace(model=object())
        def train_iteration(self,step):raise AssertionError('not reached')
    return T

def receipt(t):return dict(checkpoint_sha256='a'*64,sidecar_sha256='b'*64,component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True)
class Tests(unittest.TestCase):
    def test_post_restore_bind_and_hard_stop(self):
        calls=[];T=make_trainer()
        with patch('eight_arm_worker.load_audited_sources',return_value={'x':1}), patch('map_strategy_adapter.install_map_control',side_effect=lambda *args: calls.append(args) or {'ok':True}):
            bind_map_candidate(T,'T',capture='t02',restore_and_verify=receipt,resolve_camera_stem=lambda c:c,strategy_factory=lambda **x:x)
            t=T();t.setup();self.assertEqual(len(calls),1);self.assertEqual(t._u2_map_receipt,{'ok':True})
            with self.assertRaises(NotReleased):t.train_iteration(1001)
    def test_missing_restore_fails_before_map_install(self):
        T=make_trainer()
        with patch('eight_arm_worker.load_audited_sources',return_value={'x':1}), patch('map_strategy_adapter.install_map_control') as install:
            bind_map_candidate(T,'A',capture='t02',restore_and_verify=lambda t:{},resolve_camera_stem=lambda c:c,strategy_factory=lambda **x:x)
            with self.assertRaises(RuntimeError):T().setup()
            install.assert_not_called()
