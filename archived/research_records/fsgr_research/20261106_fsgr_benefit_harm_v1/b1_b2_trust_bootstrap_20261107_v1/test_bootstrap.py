import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import bootstrap as b
import dependency_graph as g
class Tests(unittest.TestCase):
    def setUp(self):self.graph=json.loads((Path(__file__).parent/'example_graph.json').read_text())
    def test_order(self):
        order=g.validate(self.graph);self.assertLess(order.index('core'),order.index('authority'));self.assertLess(order.index('authority'),order.index('launcher'));self.assertLess(order.index('launcher'),order.index('bootstrap'))
    def test_direct_and_transitive_cycles(self):
        for edge in (['authority','launcher'],['contracts','bootstrap'],['core','core']):
            x=copy.deepcopy(self.graph);x['edges'].append(edge)
            with self.assertRaisesRegex(ValueError,'cycle'):g.validate(x)
    def test_missing_and_duplicate_edges(self):
        x=copy.deepcopy(self.graph);x['edges'].remove(['launcher','authority'])
        with self.assertRaises(ValueError):g.validate(x)
        x=copy.deepcopy(self.graph);x['edges'].append(['bootstrap','launcher'])
        with self.assertRaises(ValueError):g.validate(x)
    def test_unknown_node(self):
        self.graph['edges'].append(['contracts','unknown'])
        with self.assertRaises(ValueError):g.validate(self.graph)
    def test_unreleased(self):
        with self.assertRaises(RuntimeError):b.verify_launcher()
        with self.assertRaises(RuntimeError):b.execute()
    def test_launcher_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'launcher';p.write_text('fake launcher');h=b.sha(p)
            with patch.object(b,'LAUNCHER',p),patch.object(b,'TRUSTED_LAUNCHER_SHA256',h):
                self.assertEqual(b.verify_launcher(),h);p.write_text('mutated')
                with self.assertRaises(ValueError):b.verify_launcher()
    def test_graph_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'graph';p.write_text(json.dumps(self.graph))
            self.assertTrue(b.verify_graph(p,b.sha(p)))
            with self.assertRaises(ValueError):b.verify_graph(p,'0'*64)
if __name__=='__main__':unittest.main()
