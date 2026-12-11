import types
import unittest
from integrated_driver import _require_setup
from correctness_release import authorize_correctness
from worker_skeleton import NotReleased

class IdentityTests(unittest.TestCase):
    def test_only_designated_direct_subclass_and_both_stay_stopped(self):
        class Paused:
            def train_iteration(self,step):raise NotReleased()
        Paused.train_iteration.__u2_guard__='hard-stop-v1'
        class Correctness(Paused):
            def train(self):raise NotReleased()
        Paused._u2_correctness_class=Correctness
        class Other(Paused):pass
        class Derived(Correctness):pass
        candidate=types.SimpleNamespace(trainer_class=Paused,row={'arm':'N'})
        def ready(cls):
            t=cls();t._u2_restored_receipt=dict(component_digests_verified=True,first_rgb_verified=True,first_photo_loss_verified=True);return t
        for cls in (Paused,Correctness):_require_setup(candidate,ready(cls))
        for cls in (Other,Derived):
            with self.assertRaises(RuntimeError):_require_setup(candidate,ready(cls))
        with self.assertRaises(NotReleased):Correctness().train()
        with self.assertRaises(NotReleased):Correctness().train_iteration(1)
        with self.assertRaises(NotReleased):authorize_correctness()
    def test_overriding_iteration_is_rejected(self):
        class Paused:
            def train_iteration(self,step):pass
        Paused.train_iteration.__u2_guard__='hard-stop-v1'
        class Incorrect(Paused):
            def train(self):pass
            def train_iteration(self,step):pass
        Paused._u2_correctness_class=Incorrect
        with self.assertRaises(RuntimeError):_require_setup(types.SimpleNamespace(trainer_class=Paused,row={'arm':'N'}),Incorrect())

if __name__ == '__main__':unittest.main()
