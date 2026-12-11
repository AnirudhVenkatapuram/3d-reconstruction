import copy
import json
from pathlib import Path
import tempfile
import unittest
import build_draft as b

def verify_local(doc):
    root=b.TARGET.resolve()
    expected={str(p.resolve()) for p in b.TARGET.glob('*.py') if not p.name.startswith('test_') and p.name!='launch_authority.py'}
    pins=doc['local_sources_observed_sha256']
    if set(pins)!=expected:raise ValueError('stale, missing or extraneous local source paths')
    for p,h in pins.items():
        if Path(p).parent!=root or b.sha(p)!=h:raise ValueError('local source changed')
    if doc.get('authority') is not None:raise ValueError('draft must not declare authority')

def verify_fixture(path,digest):
    if b.sha(path)!=digest:raise ValueError('changed bytes')

class Audit(unittest.TestCase):
    def test_actual_current_draft_and_rebuild(self):
        doc=json.loads(Path('SOURCE_AUDIT_DRAFT.json').read_text()); verify_local(doc)
        self.assertEqual(doc,b.build())
        self.assertTrue(all('b1_growth_timing_probe_20261107_v3' in p for p in doc['local_sources_observed_sha256']))
    def test_stale_v2_path_and_missing_rejected(self):
        doc=json.loads(Path('SOURCE_AUDIT_DRAFT.json').read_text());pins=doc['local_sources_observed_sha256']
        key=next(iter(pins));digest=pins.pop(key);pins[key.replace('probe_20261107_v3','probe_20261107_v2')]=digest
        with self.assertRaises(ValueError):verify_local(doc)
    def test_altered_digest_and_bytes_rejected(self):
        doc=json.loads(Path('SOURCE_AUDIT_DRAFT.json').read_text());key=next(iter(doc['local_sources_observed_sha256']))
        doc['local_sources_observed_sha256'][key]='0'*64
        with self.assertRaises(ValueError):verify_local(doc)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.py';p.write_text('old');digest=b.sha(p);p.write_text('new')
            with self.assertRaises(ValueError):verify_fixture(p,digest)

if __name__=='__main__':unittest.main()
