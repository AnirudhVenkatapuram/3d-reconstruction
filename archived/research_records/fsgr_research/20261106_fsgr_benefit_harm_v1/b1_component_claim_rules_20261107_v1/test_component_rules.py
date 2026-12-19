import unittest
from component_rules import IntervalEstimate, directional_support, bounded_equivalence, sign_reversal_supported


class ComponentRulesTest(unittest.TestCase):
    def test_directional_requires_exclusion_and_effect_margin(self):
        self.assertTrue(directional_support(IntervalEstimate(-0.005, -0.01, -0.001), 'negative'))
        self.assertFalse(directional_support(IntervalEstimate(-0.004, -0.01, -0.001), 'negative'))
        self.assertFalse(directional_support(IntervalEstimate(-0.006, -0.01, 0.0), 'negative'))
        self.assertTrue(directional_support(IntervalEstimate(0.005, 0.001, 0.01), 'positive'))
        self.assertFalse(directional_support(IntervalEstimate(0.006, 0.0, 0.01), 'positive'))

    def test_sign_reversal_needs_both_separate_effects(self):
        off = IntervalEstimate(-0.006, -0.01, -0.002)
        self.assertTrue(sign_reversal_supported(off, IntervalEstimate(0.006, 0.002, 0.01), 'negative', 'positive'))
        self.assertFalse(sign_reversal_supported(off, IntervalEstimate(0.006, -0.001, 0.01), 'negative', 'positive'))
        with self.assertRaises(ValueError):
            sign_reversal_supported(off, off, 'negative', 'negative')

    def test_nonsignificance_is_not_equivalence(self):
        self.assertFalse(bounded_equivalence(IntervalEstimate(0, -0.01, 0.01)))
        self.assertTrue(bounded_equivalence(IntervalEstimate(0, -0.004, 0.004)))
        self.assertFalse(bounded_equivalence(IntervalEstimate(0, -0.005, 0.004)))

    def test_invalid_values_fail(self):
        for triple in [(float('nan'), 0, 1), (0, 0.1, -0.1), (True, -1, 1)]:
            with self.assertRaises(ValueError):
                IntervalEstimate(*triple)
        with self.assertRaises(ValueError):
            directional_support(IntervalEstimate(0, -1, 1), 'negative', 0)


if __name__ == '__main__':
    unittest.main()
