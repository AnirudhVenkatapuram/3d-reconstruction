import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from map_binding import TrainMapBinding


class MapBindingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'image_1.npz'
        self.aligned = np.array([[0., .2], [.6, 1.]], np.float16)
        np.savez_compressed(self.path, aligned=self.aligned,
                            shifted=np.roll(self.aligned, 1, axis=0))
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.entries = {'image_1': {'path': str(self.path), 'sha256': digest}}
        self.kw = dict(ordered_train_stems=['image_1'], entries=self.entries,
                       offsets={'image_1': [1, 2]},
                       spatial_policy='full_frame_resize_bilinear_align_corners_false')

    def get(self, binding, condition='aligned', **overrides):
        args = dict(camera_index=0, batch_index=0, model_stem='image_1',
                    render_hw=(4, 5), condition=condition, device='cpu')
        args.update(overrides)
        return binding.get_map(**args)

    def test_align_then_shift_preserves_histogram_and_values(self):
        b = TrainMapBinding(**self.kw)
        actual = self.get(b)
        expected = F.interpolate(torch.from_numpy(self.aligned.astype('float32'))[None,None],
                                 size=(4,5), mode='bilinear', align_corners=False)[0,0]
        self.assertTrue(torch.equal(actual, expected))
        shifted = self.get(b, 'shifted')
        self.assertTrue(torch.equal(shifted, torch.roll(actual, (1,2), (0,1))))
        self.assertTrue(torch.equal(torch.sort(actual.flatten()).values,
                                    torch.sort(shifted.flatten()).values))

    def test_identity_and_spatial_policy_fail_closed(self):
        b = TrainMapBinding(**self.kw)
        for override in ({'batch_index':1}, {'camera_index':1},
                         {'model_stem':'image_2'}, {'render_hw':(0,1)}):
            with self.assertRaises(ValueError): self.get(b, **override)
        with self.assertRaises(ValueError):
            TrainMapBinding(**dict(self.kw, spatial_policy='unknown_crop'))

    def test_hash_and_unmatched_training_fail(self):
        with self.assertRaises(ValueError):
            TrainMapBinding(**dict(self.kw, ordered_train_stems=['image_2']))
        self.path.write_bytes(b'changed')
        with self.assertRaises(ValueError): TrainMapBinding(**self.kw)

    def test_null_and_unchanged_shifts_fail(self):
        b = TrainMapBinding(**dict(self.kw, offsets={'image_1':[4,5]}))
        with self.assertRaises(ValueError): self.get(b, 'shifted')
        np.savez_compressed(self.path, aligned=np.zeros((2,2)), shifted=np.zeros((2,2)))
        self.entries['image_1']['sha256'] = hashlib.sha256(self.path.read_bytes()).hexdigest()
        b = TrainMapBinding(**self.kw)
        with self.assertRaises(ValueError): self.get(b, 'shifted')


if __name__ == '__main__': unittest.main()
