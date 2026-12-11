import unittest
import numpy as np
from final_image_shift import half_image_shift

class ShiftTests(unittest.TestCase):
    def test_even_odd_exact_placement_and_histogram(self):
        for h,w in [(4,6),(3,5),(3,4),(1,5)]:
            a=np.arange(h*w,dtype=np.float32).reshape(h,w)/(h*w)
            shifted=half_image_shift(a,(h,w))
            for y in range(h):
                for x in range(w): self.assertEqual(shifted[(y+h//2)%h,(x+w//2)%w],a[y,x])
            np.testing.assert_array_equal(np.sort(shifted.ravel()),np.sort(a.ravel()))
            self.assertEqual(shifted.dtype,a.dtype)
            self.assertFalse(np.shares_memory(a,shifted))
    def test_shift_precedes_unchanged_error_weighting(self):
        attention=np.arange(16,dtype=np.float32).reshape(4,4)/15
        error=np.zeros((4,4),dtype=np.float32); error[0,0]=1
        original_error=error.copy()
        shifted=half_image_shift(attention,error.shape)
        post_shift_weight=shifted*error
        shift_after_weight=half_image_shift(attention*error,error.shape)
        self.assertNotEqual(float(post_shift_weight.sum()),float(shift_after_weight.sum()))
        self.assertEqual(float(post_shift_weight[0,0]),float(attention[2,2]))
        np.testing.assert_array_equal(error,original_error)
    def test_reject_invalid_inputs(self):
        a=np.ones((3,5),dtype=np.float32)
        for inp,shape in [(a,(5,3)),(a,(3,0)),(a,(3,True)),(a.ravel(),(3,5)),(a.astype(int),(3,5)),(a.tolist(),(3,5))]:
            with self.assertRaises(ValueError): half_image_shift(inp,shape)
        for bad in [float('nan'),float('inf'),-0.1,1.1]:
            b=a.copy(); b[0,0]=bad
            with self.assertRaises(ValueError): half_image_shift(b,(3,5))

if __name__=='__main__': unittest.main()

class ExistingPriorityIntegrationTest(unittest.TestCase):
    def test_actual_rank_priority_preserves_error_location(self):
        import importlib.util
        import torch
        path='/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/fsgr/fsgr/research/attention_priority.py'
        spec=importlib.util.spec_from_file_location('audited_attention_priority',path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        attention=np.arange(16,dtype=np.float32).reshape(4,4)/15
        shifted=half_image_shift(attention,(4,4))
        pred=torch.zeros((4,4,3)); gt=torch.zeros_like(pred)
        gt[0,0]=1; gt[1,0]=0.5
        priority,diag=module.attention_error_priority(torch.from_numpy(shifted),pred,gt,patch_grid=(4,4))
        aligned,_=module.attention_error_priority(torch.from_numpy(attention),pred,gt,patch_grid=(4,4))
        wrong=np.roll(aligned.numpy(),(2,2),axis=(0,1))
        self.assertEqual(int(torch.count_nonzero(priority[2:,:])),0)
        self.assertGreater(int(torch.count_nonzero(priority[:2,:])),0)
        self.assertFalse(np.array_equal(priority.numpy(),wrong))
        self.assertFalse(priority.requires_grad)
