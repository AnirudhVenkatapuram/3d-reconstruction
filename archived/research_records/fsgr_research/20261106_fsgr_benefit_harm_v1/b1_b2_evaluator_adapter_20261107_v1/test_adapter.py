import copy, tempfile, unittest
from pathlib import Path
import adapter
class Tests(unittest.TestCase):
    def test_unresolved_locks_refuse(self):
        with self.assertRaises(ValueError):adapter.validate_metadata({})
    def test_direct_execution_always_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'immutable v1'):adapter.execute('/does/not/exist',None,'/does/not/exist')
    def test_fake_file_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'not_an_image';p.write_bytes(b'test')
            entry={'path':str(p),'sha256':adapter.sha(p)};adapter.check_item(entry)
            entry['sha256']='0'*64
            with self.assertRaises(ValueError):adapter.check_item(entry)
    def test_bad_scope(self):
        with self.assertRaises(ValueError):adapter.validate_metadata({'phase':'B2','split':'test','target_optimization':False})
if __name__=='__main__':unittest.main()
