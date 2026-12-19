import copy,json
from pathlib import Path
import unittest
from validate_drafts import validate


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.specs={p:json.loads((Path(__file__).parent/f'{p}_CHILD_SPEC_DRAFT.json').read_text()) for p in ('B4','B5')}
    def test_fixed_matrices_and_evidence(self):
        for p,s in self.specs.items():self.assertEqual(validate(s),[],p)
    def test_all_null_release_hashes_block(self):
        for p,n in (('B4',132),('B5',80)):
            issues=validate(self.specs[p],release=True)
            self.assertEqual(sum('missing/invalid release' in x for x in issues),3*n)
            self.assertTrue(any('no master release' in x for x in issues))
    def test_duplicate_and_budget_fail(self):
        for p,s in self.specs.items():
            bad=copy.deepcopy(s);bad['rows'][0]=copy.deepcopy(bad['rows'][1]);bad['budget']['phase_gpu_hours']+=1
            issues=validate(bad,check_evidence=False)
            self.assertTrue(any('fixed cells' in x for x in issues))
            self.assertTrue(any('budget' in x for x in issues))
    def test_b5_panels_do_not_change_two_factors(self):
        bad=copy.deepcopy(self.specs['B5']);bad['panels']['A']['objective']='lpips_alex'
        self.assertTrue(any('confounded' in x for x in validate(bad,check_evidence=False)))
    def test_b4_interval_family_not_applied_to_b5(self):
        b4=self.specs['B4']['analysis_family']['default_intervals']
        b5=self.specs['B5']['analysis_family']['default_intervals']
        self.assertIn('df=5',b4)
        self.assertNotIn('df=5',json.dumps(self.specs['B5']))
        self.assertIn('descriptive per-scene/seed',b5)
        bad=copy.deepcopy(self.specs['B5']);bad['analysis_family']['default_intervals']=b4
        self.assertTrue(any('descriptive per-scene/seed' in x for x in validate(bad,check_evidence=False)))
    def test_nonhex_hash_rejected(self):
        bad=copy.deepcopy(self.specs['B4']);bad['rows'][0]['source_hash']='z'*64
        self.assertTrue(any('source_hash' in x for x in validate(bad,release=True,check_evidence=False)))


if __name__=='__main__':unittest.main()
