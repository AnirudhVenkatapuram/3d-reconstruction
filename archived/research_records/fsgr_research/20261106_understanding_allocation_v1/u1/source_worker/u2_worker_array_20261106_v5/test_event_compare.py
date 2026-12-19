import copy,unittest
import torch
from event_compare import capture_internal,compare
from lineage_witness import Witness,LineageRefused

class Tests(unittest.TestCase):
    def setUp(self):
        keys=('prefix','source_sha256','lineage_sha256','field_sha256','rng_sha256','camera_queue_sha256','camera_sampler_sha256','train_cameras_sha256','non_saliency_adc_sha256','strategy_settings_sha256')
        self.before={k:'a'*64 for k in keys};self.before.update(observed_prior_operations=0,boundary_count=301,all_components={k:'b'*64 for k in ('optimizers','schedulers','scaler')})
        self.w=object.__new__(Witness);self.w._active=True;self.w._captured_event=self.before
        self.a={'arm':'A','capture':'t02','seed':42,'repeat':0};self.t=dict(self.a,arm='T')
        self.x={'clone':torch.tensor([True,False]),'split':torch.tensor([False,False])}
        self.y={'clone':torch.tensor([False,True]),'split':torch.tensor([False,False])}
    def test_internal_event_and_nonzero_difference(self):
        a=capture_internal(self.w,self.a,self.before,self.x);t=capture_internal(self.w,self.t,self.before,self.y)
        out=compare(a,t);self.assertEqual(out['typed_xor']['clone'],2);self.assertFalse(out['quality_result'])
        self.x['clone'][0]=False;self.assertEqual(compare(a,t)['typed_xor']['clone'],2)
    def test_untrusted_or_mismatched_evidence_refused(self):
        with self.assertRaises(LineageRefused):capture_internal(self.w,self.a,dict(self.before),self.x)
        a=capture_internal(self.w,self.a,self.before,self.x)
        for key in ('field_sha256','rng_sha256','non_saliency_adc_sha256','lineage_sha256'):
            bad=copy.deepcopy(self.before);bad[key]='c'*64;self.w._captured_event=bad
            t=capture_internal(self.w,self.t,bad,self.y)
            with self.assertRaises(LineageRefused):compare(a,t)
        self.w._captured_event=self.before;t=capture_internal(self.w,self.t,self.before,self.x)
        with self.assertRaises(LineageRefused):compare(a,t)
        with self.assertRaises(LineageRefused):compare({'fake':True},t)
if __name__=='__main__':unittest.main()
