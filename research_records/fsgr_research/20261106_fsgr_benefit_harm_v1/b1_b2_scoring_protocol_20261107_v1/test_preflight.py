import copy, unittest
from preflight import check
H='a'*64; J='b'*64; K='c'*64

def sample():
    m={'phase':'B2','split':'validation','row_id':'x','capture':'t02','release_authorized':True,'checkpoint_step':3,'prespecified_final_step':3,'final_checkpoint_selection':'prespecified_final_step','target_camera_or_appearance_optimization':False,'reporting_test_access':False,'retain_all_per_view_metrics':True,'retain_all_conflicts':True}
    for k in ('release_receipt_sha256','checkpoint_sha256','training_receipt_sha256','config_sha256','validation_manifest_sha256','train_manifest_sha256','teacher_manifest_sha256','evaluator_source_sha256','protocol_sha256','scoring_runner_sha256'):m[k]=H
    for name,h in [('validation',H),('train',J),('teacher',K)]:m[name+'_views']=[{'id':name,'sha256':h}]
    m['metrics']={name:dict(implementation='example',version='1',preprocessing='x',reduction='mean',direction='lower' if name in ('dreamsim','lpips') else 'higher',source_sha256=H,weights_sha256=H) for name in ('dreamsim','psnr','ssim','lpips')}
    return m
class Tests(unittest.TestCase):
    def test_pass_metadata_only(self):self.assertEqual(check(sample()),[])
    def test_missing_and_leak(self):
        m=sample();m['checkpoint_sha256']=None;m['teacher_views'][0]['sha256']=H;m['metrics']['dreamsim']['weights_sha256']=None;m['retain_all_conflicts']=False
        e=check(m);self.assertIn('checkpoint_sha256',e);self.assertIn('teacher validation content overlap',e);self.assertIn('dreamsim weight lock',e);self.assertIn('conflict retention',e)
    def test_no_quality_selected_checkpoint(self):
        m=sample();m['final_checkpoint_selection']='best';self.assertIn('checkpoint selection',check(m))
    def test_release_missing(self):self.assertTrue(check({}))
if __name__=='__main__':unittest.main()
