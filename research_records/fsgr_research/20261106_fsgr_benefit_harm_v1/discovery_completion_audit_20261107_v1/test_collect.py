import tempfile,unittest
from pathlib import Path
from collect import validate_summary,contrasts
class AuditTests(unittest.TestCase):
 def test_valid_and_duplicate(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'pair';p.write_text('x');rows=[{'id':str(i),'gt':str(p),'pred':str(p),'metrics':{'dreamsim':v,'psnr':10.,'ssim':.5,'lpips':.3}} for i,v in enumerate([.1,.2,.3,.4,.5])]
   s={'status':'SCORED','split':'validation','step':29999,'dreamsim_variant':'open_clip_vitb32','per_view':rows,'dreamsim_mean':.3,'worst_20_percent_dreamsim':.5,'psnr':10.,'ssim':.5,'lpips':.3}
   self.assertTrue(validate_summary(s,set(map(str,range(5)))));rows[1]['id']='0'
   with self.assertRaises(ValueError):validate_summary(s,set(map(str,range(5))))
 def test_missing_not_filled(self):
  rows=[{'capture':'t02','seed':42,'repeat':0,'arm':a,'context':c,'status':'PASS_VALIDATED_OUTPUT','metrics':{'dreamsim_mean':v}} for a,c,v in [('C11','off',.2),('C00','off',.3),('C11','aligned',.4),('C00','aligned',.25)]]
  x=contrasts(rows)[0];self.assertAlmostEqual(x['E_off'],-.1);self.assertAlmostEqual(x['E_on'],.15);self.assertAlmostEqual(x['D'],.25);self.assertIsNone(x['R_off'])
if __name__=='__main__':unittest.main(verbosity=2)
