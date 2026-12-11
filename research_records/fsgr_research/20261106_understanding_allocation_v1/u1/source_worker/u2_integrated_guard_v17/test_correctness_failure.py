import hashlib,json,tempfile,unittest
from pathlib import Path
from correctness_failure import failure_sink
class Tests(unittest.TestCase):
    def test_exclusive_owned_failure(self):
        with tempfile.TemporaryDirectory() as d:
            task='U2-t02-42-0-F';p=Path(d)/task;p.mkdir();owner=p/'OWNER.json';owner.write_text(json.dumps({'task_id':task}));sha=hashlib.sha256(owner.read_bytes()).hexdigest()
            sink=failure_sink(p,task,sha,'123_0');sink(ValueError('not persisted'))
            record=json.loads((p/'CORRECTNESS_FAILURE.json').read_text());self.assertEqual(record['error_type'],'ValueError');self.assertNotIn('not persisted',str(record))
            with self.assertRaises(FileExistsError):sink(RuntimeError())
            with self.assertRaises(RuntimeError):failure_sink(p,task,'0'*64,'123_0')
if __name__=='__main__':unittest.main()
