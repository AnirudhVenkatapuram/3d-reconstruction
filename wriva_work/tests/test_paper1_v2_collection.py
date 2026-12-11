"""Scientific pairing checks: target identity and missing cells change estimands."""
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/paper1_v2_collect.py'
spec = importlib.util.spec_from_file_location('collector_v2', SCRIPT)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def four_cells():
    values = {('reconstruction','nerfacto'):(1.,3.), ('reconstruction','splatfacto'):(0.,1.),
              ('heldout','nerfacto'):(2.,4.), ('heldout','splatfacto'):(4.,6.)}
    return [(dict(scene='capture_a',budget=75,pose_source='wriva',seed=42,track=t,renderer=r),
             {'a':{'dreamsim':a},'b':{'dreamsim':b}}) for (t,r),(a,b) in values.items()]


class PairingTests(unittest.TestCase):
    def test_known_target_inclusion_difference_in_differences(self):
        result = collector.paired_contrasts(four_cells())
        self.assertEqual(len(result),1)
        row=result[0]
        self.assertEqual(row['n_common'],2)
        self.assertEqual(row['reconstruction_splat_minus_nerf'],-1.5)
        self.assertEqual(row['heldout_splat_minus_nerf'],2.)
        self.assertEqual(row['nerfacto_target_inclusion'],-1.)
        self.assertEqual(row['splatfacto_target_inclusion'],-4.5)
        self.assertEqual(row['renderer_by_target_inclusion'],-3.5)

    def test_only_matched_targets_contribute(self):
        cells=four_cells()
        del cells[-1][1]['b']
        row=collector.paired_contrasts(cells)[0]
        self.assertEqual(row['n_common'],1)
        self.assertEqual(row['common_stems'],'a')
        self.assertEqual(row['reconstruction_splat_minus_nerf'],-1.)
        self.assertEqual(row['heldout_splat_minus_nerf'],2.)

    def test_missing_cells_do_not_become_zero_quality(self):
        self.assertEqual(collector.paired_contrasts(four_cells()[:-1]),[])
        cells=four_cells()
        cells[-1][1].clear()
        self.assertEqual(collector.paired_contrasts(cells),[])

    def test_seeds_and_captures_are_never_cross_paired(self):
        cells=four_cells()
        cells[-1][0]['seed']=43
        self.assertEqual(collector.paired_contrasts(cells),[])
        cells[-1][0]['seed']=42
        cells[-1][0]['scene']='different_capture'
        self.assertEqual(collector.paired_contrasts(cells),[])


if __name__ == '__main__':
    unittest.main()
