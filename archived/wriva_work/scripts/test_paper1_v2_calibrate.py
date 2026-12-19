"""Numerical/protocol checks for fresh calibration, without GPU inference."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from paper1_v2_calibrate import align_centers, export_track, native_intrinsics, validate_pair


def camera(name, position):
    t = np.eye(4)
    t[:3, 3] = position
    return dict(file_path=name, transform_matrix=t.tolist(), camera_model='OPENCV',
                w=1008, h=756, fl_x=800., fl_y=801., cx=504., cy=378., k1=0., k2=0., p1=0., p2=0.)


class CalibrationTest(unittest.TestCase):
    def test_sim3_recovery_and_scored_view_exclusion(self):
        angle = .7
        r = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        t, scale = np.array([3., -4., 8.]), 2.75
        positions = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [2, 2, 1], [9, 8, 7]])
        est = {str(i): camera(str(i), p) for i, p in enumerate(positions)}
        ref = {str(i): camera(str(i), scale * r @ p + t) for i, p in enumerate(positions)}
        ref['4']['transform_matrix'][0][3] += 1000  # deliberately corrupt scored target
        aligned, meta = align_centers(est, ref, set(['0', '1', '2', '3']))
        np.testing.assert_allclose(meta['rotation'], r, atol=1e-12)
        np.testing.assert_allclose(meta['translation'], t, atol=1e-12)
        self.assertAlmostEqual(meta['scale'], scale, places=12)
        self.assertNotIn('4', meta['alignment_filenames'])
        np.testing.assert_allclose(np.array(aligned['4']['transform_matrix'])[:3, 3], scale * r @ positions[4] + t, atol=1e-12)
        np.testing.assert_allclose(np.array(aligned['0']['transform_matrix'])[:3, :3], r, atol=1e-12)
        np.testing.assert_allclose(np.array(est['0']['transform_matrix'])[:3, :3], np.eye(3))

    def test_collinear_centers_rejected(self):
        est = {str(i): camera(str(i), [i, 0, 0]) for i in range(4)}
        with self.assertRaisesRegex(ValueError, 'Collinear'):
            align_centers(est, est, set(est))

    def test_intrinsic_resize_padding_inverse_portrait_and_landscape(self):
        original_k = np.array([[800, 0, 400], [0, 810, 300], [0, 0, 1]], dtype=float)
        for width, height in [(1008, 756), (756, 1008), (1007, 754)]:
            side = max(width, height)
            padding = [(side - width) // 2, (side - height) // 2]
            ratio = 518 / side
            padded = original_k.copy()
            padded[0, 2] += padding[0]
            padded[1, 2] += padding[1]
            padded[:2] *= ratio
            coords = np.array([padding[0] * ratio, padding[1] * ratio])
            np.testing.assert_allclose(native_intrinsics(padded, coords, width, height), original_k, atol=1e-12)

    def test_overlap_distortion_and_missing_target_coverage(self):
        frames = [camera(f'images/{i}.png', [i % 2, i // 2, 0]) for i in range(6)]
        rec = dict(frames=frames, train_filenames=[f['file_path'] for f in frames], val_filenames=['images/4.png'], test_filenames=['images/5.png'])
        held = copy.deepcopy(rec)
        held['train_filenames'] = [f['file_path'] for f in frames[:4]]
        reference, support = validate_pair(rec, held)
        self.assertEqual(len(support), 4)
        bad = copy.deepcopy(held)
        bad['train_filenames'].append('images/5.png')
        with self.assertRaisesRegex(ValueError, 'Held-out support'):
            validate_pair(rec, bad)
        for x in [rec, held]:
            x['frames'][0]['k1'] = .01
        with self.assertRaisesRegex(ValueError, 'zero-distortion'):
            validate_pair(rec, held)
        for x in [rec, held]:
            x['frames'][0]['k1'] = 0
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'images').mkdir()
            selected = {k: v for k, v in reference.items() if k != 'images/5.png'}
            result = export_track(root, 'heldout', held, selected, {}, 'colmap')
            self.assertEqual(result['coverage']['designated_scoring_count'], 1)
            self.assertEqual(result['coverage']['available_scoring_count'], 0)
            self.assertFalse(result['runnable'])
            self.assertEqual(result['coverage']['unavailable_filenames']['test_filenames'], ['images/5.png'])
            data = json.loads((root / 'heldout/transforms.json').read_text())
            self.assertTrue(all(f['k1'] == 0 for f in data['frames']))


if __name__ == '__main__':
    unittest.main()
