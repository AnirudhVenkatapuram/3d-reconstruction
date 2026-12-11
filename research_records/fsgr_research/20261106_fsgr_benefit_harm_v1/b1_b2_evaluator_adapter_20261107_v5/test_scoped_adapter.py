import contextlib
import types
import unittest
from unittest.mock import patch
import adapter
import eval_hook
import teacher_attest

class Scoped(unittest.TestCase):
    def test_arm_maps_to_hook_and_exit(self):
        for arm,expected in [('N',False),('Z',False),('C00',True),('C10',True),('C01',True),('C11',True)]:
            spec={'arm':arm,'files':{'checkpoint':{'path':'f','sha256':'x'},'config':{'path':'cfg'}},'final_step':29999}
            seen=[]
            @contextlib.contextmanager
            def fake(path,digest,step,attest,*,expected_teacher):
                seen.append(('enter',expected_teacher));yield [{'status':'fake'}];seen.append(('exit',expected_teacher))
            def setup(path,**kw):seen.append(('eval',kw['test_mode']));return (1,2,3,4)
            with self.subTest(arm=arm),patch.object(eval_hook,'_eval_hook',fake):
                self.assertEqual(adapter._eval_setup_scoped(spec,setup,lambda c:c),(1,2,3,4))
                self.assertEqual(seen,[('enter',expected),('eval','val'),('exit',expected)])
    def test_unknown_arm_and_direct_renderer_block(self):
        with self.assertRaises(RuntimeError):adapter._eval_setup_scoped({'arm':'CS'},None,None)
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):adapter.eval_setup_scoped({},None,None)
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):adapter.render_float_metrics({},[],None,None)
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):teacher_attest.verify(None,{})

if __name__=='__main__':unittest.main()
