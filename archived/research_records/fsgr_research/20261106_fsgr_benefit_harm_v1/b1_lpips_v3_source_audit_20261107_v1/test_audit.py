import json
from pathlib import Path
import tempfile
import unittest
import build_draft as b

def verify_local(doc):
    target=b.TARGET.resolve()
    expected={str(p.resolve()) for p in b.TARGET.glob('*.py') if not p.name.startswith('test_')}
    pins=doc['local_sources_observed_sha256']
    if set(pins)!=expected:raise ValueError('stale, missing or extra calibration local source')
    for path,digest in pins.items():
        if Path(path).parent!=target or b.sha(path)!=digest:raise ValueError('changed source')
    if doc.get('authority') is not None:raise ValueError('draft cannot authorize')

class Audit(unittest.TestCase):
    def test_actual_inventory_rebuild(self):
        doc=json.loads(Path('SOURCE_AUDIT_DRAFT.json').read_text());verify_local(doc)
        self.assertEqual(doc,b.build());self.assertEqual(len(doc['training_view_references_not_rehashed']),16)
    def test_stale_previous_path_and_bad_digest(self):
        doc=json.loads(Path('SOURCE_AUDIT_DRAFT.json').read_text());pins=doc['local_sources_observed_sha256'];key=next(iter(pins));digest=pins.pop(key)
        pins[key.replace('calibration_20261107_v3','calibration_20261107_v2')]=digest
        with self.assertRaises(ValueError):verify_local(doc)
        doc=json.loads(Path('SOURCE_AUDIT_DRAFT.json').read_text());doc['local_sources_observed_sha256'][key]='0'*64
        with self.assertRaises(ValueError):verify_local(doc)
    def test_changed_fixture_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';p.write_text('original');digest=b.sha(p);p.write_text('modified')
            with self.assertRaises(RuntimeError):b.pin(p,digest)

if __name__=='__main__':unittest.main()
