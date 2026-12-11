import tempfile,unittest
from pathlib import Path
from post_fit import run
class Metrics(unittest.TestCase):
 def test_tail_and_complete_rows(self):
  rows=[{'id':str(i),'metrics':{'dreamsim':v}} for i,v in enumerate([.1,.2,.3,.4,.5,.6])]
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'out.json';out=run(29999,[r['id'] for r in rows],lambda:rows,p)
   self.assertEqual(out['worst_20_percent_view_count'],2);self.assertAlmostEqual(out['worst_20_percent_dreamsim_mean'],.55);self.assertEqual(len(out['rows']),6);self.assertTrue(p.exists())
 def test_refuses_incomplete_or_wrong_step(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'out';
   with self.assertRaises(ValueError):run(29998,['x'],lambda:[],p)
   with self.assertRaises(ValueError):run(29999,['x'],lambda:[],p)
if __name__=='__main__':unittest.main(verbosity=2)
