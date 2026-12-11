import hashlib
import tempfile
import unittest
from pathlib import Path
import torch
from map_candidate import priority_for_arm,verify_teacher_cache

class Tests(unittest.TestCase):
    def test_shift_final_image_before_error_and_histogram(self):
        a=torch.arange(6,dtype=torch.float32).reshape(2,3)/5
        pred=torch.zeros((5,7,3)); gt=torch.zeros_like(pred);gt[0,0]=1;gt[1,0]=.5
        p,aligned,da=priority_for_arm('A',a,pred,gt,patch_grid=(5,7))
        t,shifted,dt=priority_for_arm('T',a,pred,gt,patch_grid=(5,7))
        torch.testing.assert_close(shifted,torch.roll(aligned,(2,3),(0,1)))
        torch.testing.assert_close(torch.sort(shifted.flatten()).values,torch.sort(aligned.flatten()).values)
        self.assertEqual(dt['shift_pixels'],[2,3]); self.assertEqual(int(torch.count_nonzero(t[2:])),0)
        self.assertFalse(torch.equal(t,torch.roll(p,(2,3),(0,1))))
        self.assertFalse(t.requires_grad)
    def test_reject_invalid(self):
        img=torch.zeros((3,3,3))
        with self.assertRaises(ValueError): priority_for_arm('Z',torch.ones(3,3),img,img)
        with self.assertRaises(ValueError): priority_for_arm('T',torch.full((3,3),float('nan')),img,img)
        with self.assertRaises(ValueError): priority_for_arm('A',torch.ones(3,3)*2,img,img)
    def test_teacher_hash_and_context_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); teacher=root/'teacher';teacher.write_bytes(b'teacher'); a=root/'a';a.write_bytes(b'cache')
            sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
            entries={'a':dict(path=a,sha256=sha(a),context_stems=['a'])}
            self.assertTrue(verify_teacher_cache(entries,['a'],['test'],teacher,sha(teacher)))
            entries['a']['context_stems']=['a','test']
            with self.assertRaises(ValueError): verify_teacher_cache(entries,['a'],['test'],teacher,sha(teacher))
            entries['a']['context_stems']=['a'];a.write_bytes(b'changed')
            with self.assertRaises(RuntimeError): verify_teacher_cache(entries,['a'],['test'],teacher,sha(teacher))
            with self.assertRaises(ValueError): verify_teacher_cache(entries,['a'],['a'],teacher,sha(teacher))

if __name__=='__main__':unittest.main()
