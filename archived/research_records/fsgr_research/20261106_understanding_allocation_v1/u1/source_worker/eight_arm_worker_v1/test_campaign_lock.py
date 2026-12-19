import unittest
from pathlib import Path
from campaign_lock import draft_task_lock,_add
from campaign_worker import task_row

class Tests(unittest.TestCase):
    def test_real_metadata_builds_draft_without_hashing_large_inputs(self):
        row=task_row('t02',42,0,'F');lock=draft_task_lock(row)
        self.assertGreater(len(lock['sources']),10);self.assertGreater(len(lock['inputs']),170)
        self.assertIn(str(Path(row['prefixdir']).resolve()/'paired_prefix.json'),lock['inputs'])
        self.assertTrue(any('model.safetensors' in p or 'f164acf' in p for p in lock['inputs']))
    def test_conflicting_alias_pins_and_row_tamper_fail(self):
        table={};_add(table,'/tmp/a','a'*64)
        with self.assertRaises(RuntimeError):_add(table,'/tmp/a','b'*64)
        row=task_row('t02',42,0,'F');row['repeat']=1
        with self.assertRaises(RuntimeError):draft_task_lock(row)

class ClaimWiringTests(unittest.TestCase):
    def test_pinned_lock_and_no_overwrite_wiring(self):
        import hashlib,json,tempfile
        from unittest.mock import patch
        from campaign_lock import claim_planned_output
        from campaign_worker import task_row
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=root/'src';src.write_bytes(b's');inp=root/'in';inp.write_bytes(b'i')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            lock={'sources':{str(src):digest(src)},'inputs':{str(inp):digest(inp)}}
            lp=root/'lock.json';lp.write_text(json.dumps(lock));row=task_row('t02',42,0,'N');row['output_dir']=str(root/row['task_id'])
            with patch('campaign_lock.draft_task_lock',return_value=lock):
                p=claim_planned_output(row,lp,digest(lp));self.assertTrue((p/'OWNER.json').exists())
                with self.assertRaises(FileExistsError):claim_planned_output(row,lp,digest(lp))
                with self.assertRaises(RuntimeError):claim_planned_output(row,lp,'0'*64)
