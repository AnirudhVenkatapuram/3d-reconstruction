import tempfile,types,unittest
from dataclasses import dataclass
from pathlib import Path
from probe_paths import bind_probe,ProbePathError
@dataclass(frozen=True)
class C:
    row:dict
    config:object
class Tests(unittest.TestCase):
    def test_distinct_path_preserves_scientific_row(self):
        with tempfile.TemporaryDirectory() as d:
            c=C({'task_id':'U2-t02-42-0-A','output_dir':str(Path(d)/'science'/'U2-t02-42-0-A')},types.SimpleNamespace(output_dir=None))
            p={'id':'U2-probe-01','task_id':c.row['task_id']};m={'phase':'U2','mode':'correctness','probes':[p]}
            result,receipt=bind_probe(c,p,m,root=Path(d)/'probes')
            self.assertNotEqual(result.row['output_dir'],c.row['output_dir']);self.assertEqual(Path(result.row['output_dir']).name,c.row['task_id']);self.assertEqual(receipt['probe_id'],p['id']);self.assertIsNone(c.config.output_dir)
    def test_reject_duplicate_wrong_task_and_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'probes';task='U2-t02-42-0-A';p={'id':'U2-probe-01','task_id':task};c=C({'task_id':task,'output_dir':str(root/p['id']/task)},types.SimpleNamespace(output_dir=None))
            with self.assertRaises(ProbePathError):bind_probe(c,p,{'phase':'U2','mode':'correctness','probes':[p]},root=root)
            c.row['output_dir']=str(Path(d)/'science'/task)
            with self.assertRaises(ProbePathError):bind_probe(c,p,{'phase':'U2','mode':'correctness','probes':[p,p]},root=root)
            with self.assertRaises(ProbePathError):bind_probe(c,{'id':'U2-probe-01','task_id':'other'},{'phase':'U2','mode':'correctness','probes':[p]},root=root)
if __name__=='__main__':unittest.main()
