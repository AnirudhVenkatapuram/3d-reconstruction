import unittest
from confirmation_contrasts import analyze, SCENES, SEEDS, CONTEXTS, ARMS


def rows():
    # Increasing scene-level differences yield nonzero, analytically checkable SE.
    for index, scene in enumerate(SCENES):
        for seed in SEEDS:
            for context in CONTEXTS:
                for arm in ARMS:
                    score = 1.0
                    if arm == 'C11':
                        score += (index + 1) * (0.01 if context == 'off' else 0.03)
                    elif arm == 'C10':
                        score += 0.01
                    elif arm == 'CS':
                        score += 0.02
                    yield {'scene': scene, 'seed': seed, 'context': context, 'arm': arm, 'dreamsim_mean': score}


class TestConfirmationContrasts(unittest.TestCase):
    def test_paired_scene_contrasts(self):
        result = analyze(list(rows()))
        self.assertAlmostEqual(result['summary']['D']['mean'], 0.07)
        self.assertAlmostEqual(result['summary']['E_off']['mean'], 0.035)
        self.assertAlmostEqual(result['summary']['E_aligned']['mean'], 0.105)
        self.assertAlmostEqual(result['summary']['R_aligned']['mean'], 0.095)
        self.assertAlmostEqual(result['summary']['K_aligned']['mean'], 0.085)
        self.assertAlmostEqual(result['summary']['D']['standard_error'], (0.0014 / 6)**0.5)
        self.assertEqual(result['summary']['D']['n_scenes'], 6)

    def test_missing_duplicate_nonfinite_are_errors(self):
        data = list(rows())
        with self.assertRaisesRegex(ValueError, 'missing'):
            analyze(data[:-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            analyze(data + [data[0]])
        data[0]['dreamsim_mean'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            analyze(data)


if __name__ == '__main__':
    unittest.main()
