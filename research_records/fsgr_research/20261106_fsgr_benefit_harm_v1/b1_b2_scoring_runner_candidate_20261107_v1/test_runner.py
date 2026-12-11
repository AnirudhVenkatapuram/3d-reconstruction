import unittest
from runner import verify_rows,check_bindings
class Tests(unittest.TestCase):
    def test_fail_missing_release(self):
        with self.assertRaises(ValueError):check_bindings({},None,{})
    def test_metrics_and_order(self):
        v=[{'id':'a'}]; r=[{'id':'a','metrics':dict(dreamsim=.1,psnr=10,ssim=.9,lpips=.2)}]
        self.assertEqual(verify_rows(v,r),r)
        for bad in ([{'id':'b','metrics':r[0]['metrics']}],[{'id':'a','metrics':dict(r[0]['metrics'],lpips=float('nan'))}],[]):
            with self.assertRaises(ValueError):verify_rows(v,bad)
if __name__=='__main__':unittest.main()
