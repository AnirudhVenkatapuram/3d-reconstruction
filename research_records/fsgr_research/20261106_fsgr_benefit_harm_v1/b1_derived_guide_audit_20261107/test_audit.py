import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import audit


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old_root, self.old_counts = audit.ROOT, audit.EXPECTED_COUNTS
        audit.ROOT, audit.EXPECTED_COUNTS = self.root, {'t02': 1}
        self.addCleanup(self.restore)
        derived = self.root / '20261101_t02_paired_growth_attribution_v1'
        guide = derived / 'guides' / 'image_1.npz'
        guide.parent.mkdir(parents=True)
        guide.write_bytes(b'guide')
        alias = self.root / 'alias'
        alias.symlink_to(derived, target_is_directory=True)
        self.guide = guide
        self.plan = derived / 'PLAN.json'
        self.plan.write_text(json.dumps({'input_sha256': {
            str(alias / 'guides' / guide.name): hashlib.sha256(b'guide').hexdigest()}}))
        prov = self.root / '20261028_t02_heldout_attention_cache_v1/attention/provenance.json'
        prov.parent.mkdir(parents=True)
        prov.write_text(json.dumps({'train_only': True, 'input_sha256': {'images/image_1.png': 'x'}}))

    def restore(self):
        audit.ROOT, audit.EXPECTED_COUNTS = self.old_root, self.old_counts

    def test_alias_and_hash_are_checked(self):
        self.assertEqual(audit.audit('t02')['issues'], [])
        self.guide.write_bytes(b'changed')
        self.assertTrue(any('hash mismatch' in s for s in audit.audit('t02')['issues']))

    def test_zero_coverage_fails(self):
        self.plan.write_text(json.dumps({'input_sha256': {}}))
        issues = audit.audit('t02')['issues']
        self.assertTrue(any('expected 1 guides, got 0' in s for s in issues))
        self.assertTrue(any('ID mismatch' in s for s in issues))


if __name__ == '__main__':
    unittest.main()
