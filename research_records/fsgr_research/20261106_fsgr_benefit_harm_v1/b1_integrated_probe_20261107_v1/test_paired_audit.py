import copy
import unittest
import torch
from paired_audit import compare


def fixture():
    captures = [{'signed': torch.tensor([1.]), 'absolute': torch.tensor([2.]), 'radii': torch.tensor([1.])},
                {'signed': torch.tensor([3.]), 'absolute': torch.tensor([4.]), 'radii': torch.tensor([1.])}]
    rows = {}
    for arm in ('C00', 'C10', 'C01', 'C11'):
        with_feature = arm in ('C10', 'C11')
        adc_feature = arm in ('C01', 'C11')
        rows[arm] = {'receipt': {'status': 'OBSERVED_NEEDS_PAIRED_AUDIT', 'arm': arm,
                                 'capture': 't02', 'seed': 42, 'step': 1001,
                                 'first_state': {'rng': 'x'}},
                     'tensors': {'captures': copy.deepcopy(captures),
                                 'applied_gradients': {'p': torch.tensor([2. if with_feature else 1.])},
                                 'adc_consumed': {'absolute': torch.tensor([4. if adc_feature else 2.])}}}
    return rows


class AuditTest(unittest.TestCase):
    def test_matched_routes_pass(self):
        self.assertEqual(compare(fixture(), atol=0, rtol=0)['status'], 'PASS_COMPARISON')
    def test_wrong_adc_fails(self):
        rows = fixture()
        rows['C01']['tensors']['adc_consumed']['absolute'] = torch.tensor([2.])
        self.assertEqual(compare(rows, atol=0, rtol=0)['status'], 'FAIL_COMPARISON')
    def test_mismatched_restore_fails(self):
        rows = fixture()
        rows['C01']['receipt']['first_state'] = {'rng': 'other'}
        with self.assertRaisesRegex(RuntimeError, 'complete-state'): compare(rows, atol=0, rtol=0)


if __name__ == '__main__': unittest.main()
