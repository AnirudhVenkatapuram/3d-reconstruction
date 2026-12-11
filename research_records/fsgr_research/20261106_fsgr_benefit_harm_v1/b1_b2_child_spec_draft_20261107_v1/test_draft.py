import copy,json
from pathlib import Path
import unittest
from validate_draft import validate


class DraftTests(unittest.TestCase):
    def setUp(self):self.spec=json.loads((Path(__file__).parent/'B2_CHILD_SPEC_DRAFT.json').read_text())
    def test_fixed_matrix_and_evidence(self):self.assertEqual(validate(self.spec),[])
    def test_all_null_hashes_block_release(self):
        issues=validate(self.spec,release=True)
        self.assertEqual(sum('missing/invalid release' in x for x in issues),144)
        self.assertTrue(any('no master release' in x for x in issues))
    def test_duplicate_and_changed_cap_fail(self):
        bad=copy.deepcopy(self.spec);bad['rows'][0]=copy.deepcopy(bad['rows'][1]);bad['budget']['phase_gpu_hours']+=1
        issues=validate(bad,check_evidence=False)
        self.assertTrue(any('48 fixed' in x for x in issues));self.assertTrue(any('budget' in x for x in issues))
    def test_sham_settings_and_resource_distinction(self):
        bad=copy.deepcopy(self.spec);bad['shared_recipe']['beta']=0;bad['shared_recipe']['algorithmic_max_gaussians']=5000000
        issues=validate(bad,check_evidence=False)
        self.assertTrue(any('feature recipe' in x for x in issues));self.assertTrue(any('resource abort' in x for x in issues))
    def test_nonhex_hash_cannot_pass(self):
        bad=copy.deepcopy(self.spec);bad['rows'][0]['source_hash']='z'*64
        self.assertTrue(any('source_hash' in x for x in validate(bad,release=True,check_evidence=False)))


if __name__=='__main__':unittest.main()
