import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
import layout
import config_lock

class Preflight(unittest.TestCase):
    def spec(self, root):
        root=Path(root)/'task'; return {'output_dir':str(root),'setup_output_root':str(root), 'setup_output_dir':str(root/'trainer'), 'checkpoint_output_dir':str(root/'trainer'/'experiment'/'method'/'date'/'nerfstudio_models')}
    def test_layout_config_computed_exactly(self):
        with tempfile.TemporaryDirectory() as d:
            spec=self.spec(d)
            c=types.SimpleNamespace(output_dir=Path(spec['setup_output_dir']),save_only_latest_checkpoint=False,get_checkpoint_dir=lambda:Path(spec['checkpoint_output_dir']))
            self.assertEqual(layout.validate_config(c,spec),spec['checkpoint_output_dir'])
            c.get_checkpoint_dir=lambda:Path(spec['setup_output_dir'])/'other'
            with self.assertRaises(RuntimeError): layout.validate_config(c,spec)
            c.get_checkpoint_dir=lambda:Path(spec['checkpoint_output_dir']); c.save_only_latest_checkpoint=True
            with self.assertRaises(RuntimeError): layout.validate_config(c,spec)
    def test_rejects_setup_escape_or_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            spec=self.spec(d); spec['setup_output_dir']=str(Path(d)/'other')
            with self.assertRaises(RuntimeError): layout.validate(spec)
            spec=self.spec(d); Path(spec['output_dir']).symlink_to(d, target_is_directory=True)
            with self.assertRaises(RuntimeError): layout.validate(spec)
    def test_config_comparison_authority_unset(self):
        with self.assertRaisesRegex(RuntimeError,'no independent authority'): config_lock.verify_live_config(None,{})
    def test_unreleased_entry_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            receipt=Path(d)/'preflight.json'
            cmd=[sys.executable,'child_entry.py','--receipt','missing','--spec','missing','--provider','missing','--output','missing','--preflight-receipt',str(receipt)]
            result=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            row=json.loads(receipt.read_text()); self.assertEqual(row['status'],'FAIL'); self.assertIn('NOT RELEASED',row['error'])
            old=receipt.read_bytes(); again=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(again.returncode,0); self.assertEqual(old,receipt.read_bytes())

if __name__=='__main__': unittest.main()
