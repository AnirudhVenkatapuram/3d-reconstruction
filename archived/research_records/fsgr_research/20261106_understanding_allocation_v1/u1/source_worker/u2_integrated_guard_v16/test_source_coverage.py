import unittest,contextlib,tempfile,types,os
from unittest.mock import patch
import gsplat.strategy.ops as ops
from frozen_topology_replay import install_topology_tape
import gsplat.strategy.default as default
from source_coverage import check_strategy,CoverageRefused,PAIRED_STATE_SHA
class Tests(unittest.TestCase):
    def test_real_native_and_instance_override(self):
        strategy=default.DefaultStrategy()
        self.assertEqual(check_strategy(strategy),'native')
        strategy._grow_gs=lambda *a:None
        with self.assertRaises(CoverageRefused):check_strategy(strategy)
    def test_real_record_tape_wrappers_are_accepted(self):
        strategy=default.DefaultStrategy();model=types.SimpleNamespace(strategy=strategy)
        with tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as stack:
            for module in (ops,default):
                for name in ('duplicate','split','remove'):stack.enter_context(patch.object(module,name,getattr(module,name)))
            install_topology_tape(model,os.path.join(d,'tape'),reference=None)
            self.assertEqual(check_strategy(strategy),'native')
    def test_unknown_class_refused(self):
        class Fake(default.DefaultStrategy):pass
        with self.assertRaises(CoverageRefused):check_strategy(Fake())
        self.assertEqual(len(PAIRED_STATE_SHA),64)
if __name__=='__main__':unittest.main()
