import copy,json
from pathlib import Path
import unittest
from validate_draft import validate


class DraftTest(unittest.TestCase):
    def setUp(self):self.spec=json.loads((Path(__file__).parent/'B3_CHILD_SPEC_DRAFT.json').read_text())
    def test_exact_planning_matrix_and_evidence(self):
        self.assertEqual(validate(self.spec),[])
    def test_every_missing_hash_blocks_release(self):
        issues=validate(self.spec,release=True)
        self.assertEqual(sum('missing/invalid release' in x for x in issues),120)
        self.assertTrue(any('no master release' in x for x in issues))
    def test_duplicate_cell_or_bad_cap_fails(self):
        bad=copy.deepcopy(self.spec);bad['rows'][0]=copy.deepcopy(bad['rows'][1])
        self.assertTrue(any('40 distinct' in x for x in validate(bad,check_evidence=False)))
        bad=copy.deepcopy(self.spec);bad['budget']['phase_gpu_hours']=45
        self.assertTrue(any('budget' in x for x in validate(bad,check_evidence=False)))
    def test_null_and_nonhex_hashes_cannot_pass(self):
        bad=copy.deepcopy(self.spec);bad['rows'][0]['source_hash']='z'*64
        self.assertTrue(any('source_hash' in x for x in validate(bad,release=True,check_evidence=False)))

if __name__=='__main__':unittest.main()
