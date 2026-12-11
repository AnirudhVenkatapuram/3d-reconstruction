import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import adapter
import eval_authority
import eval_integrity
import eval_guard
from test_eval_guard import Pipeline,Model,Teacher

class Integration(unittest.TestCase):
    def test_digest_detects_tensor_and_camera_changes(self):
        pipeline=Pipeline().eval().requires_grad_(False);before=eval_integrity.state(pipeline)
        with torch.no_grad():pipeline.model.weight.add_(1)
        self.assertNotEqual(before,eval_integrity.state(pipeline))
        camera=SimpleNamespace(camera_to_worlds=torch.zeros(1,3,4),fx=torch.ones(1),fy=torch.ones(1),cx=torch.ones(1),cy=torch.ones(1),height=torch.ones(1),width=torch.ones(1),camera_type=torch.ones(1),distortion_params=None,metadata={})
        before=eval_integrity.camera(camera);camera.fx.add_(1)
        self.assertNotEqual(before,eval_integrity.camera(camera))
    def test_missing_authority_and_public_paths_refuse(self):
        with self.assertRaisesRegex(RuntimeError,'authority absent'):eval_authority.verify_config(None,{})
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):adapter.eval_setup_scoped({},None,None)
        with self.assertRaisesRegex(RuntimeError,'NOT RELEASED'):adapter.render_float_metrics({},[],None,None)
    def test_adapter_source_guards_before_target_loop(self):
        tree=ast.parse(Path(adapter.__file__).read_text())
        func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='render_float_metrics')
        nodes=list(ast.walk(func));guards=[x for x in nodes if isinstance(x,ast.With) and any(isinstance(i.context_expr,ast.Call) and isinstance(i.context_expr.func,ast.Attribute) and i.context_expr.func.attr=='_eval_only' for i in x.items)]
        self.assertEqual(len(guards),1)
        guarded_loops=[n for n in ast.walk(guards[0]) if isinstance(n,ast.For)]
        self.assertTrue(guarded_loops)

if __name__=='__main__':unittest.main()
