import unittest
from lpips_calibration import calibrate


def fixture():
    views = {'captures': {c: {'views': [{'path': f'images/{i}.png'} for i in range(8)]} for c in ('t02', 't04')}}
    rows = [{'capture': c, 'path': f'images/{i}.png', 'seed': 42, 'checkpoint_step': 1000,
             'beta_vggt_rgb_grad_norm': i+1, 'lpips_rgb_grad_norm': 2*(i+1)}
            for c in ('t02', 't04') for i in range(8)]
    return views, rows


class CalibrationTest(unittest.TestCase):
    def test_ratio_of_medians(self):
        views, rows = fixture()
        result = calibrate(views, rows)
        self.assertEqual(result['coefficient'], 0.5)
        self.assertEqual(result['views'], 16)

    def test_missing_duplicate_zero_and_wrong_prefix_fail(self):
        views, rows = fixture()
        with self.assertRaisesRegex(ValueError, 'missing'):
            calibrate(views, rows[:-1])
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            calibrate(views, rows + [rows[0]])
        rows[0]['lpips_rgb_grad_norm'] = 0
        with self.assertRaisesRegex(ValueError, 'zero'):
            calibrate(views, rows)
        rows[0]['lpips_rgb_grad_norm'] = 1
        rows[0]['checkpoint_step'] = 999
        with self.assertRaisesRegex(ValueError, 'prefix'):
            calibrate(views, rows)


if __name__ == '__main__':
    unittest.main()
