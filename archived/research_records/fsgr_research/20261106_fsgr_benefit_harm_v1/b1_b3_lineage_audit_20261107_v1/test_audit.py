import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import audit


def fixture():
    root = audit.ROOT
    def read(name): return json.loads((root/name).read_text())
    return [read('b1_b3_child_spec_draft_20261107_v1/B3_CHILD_SPEC_DRAFT.json'),
            read('PLANNED_TASKS_v1.json'),
            read('b1_master_20261107_v2/B3_CONFIG_RECEIPT_22613581.json'),
            read('b1_b3_reconciled_provider_20261107_v2/SOURCE_SPEC.json'),
            read('b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json'),
            read('b1_master_20261107_v2/GUIDE_RECEIPT_22611778.json')]


class AuditTest(unittest.TestCase):
    def test_actual_small_metadata_and_sources(self):
        self.assertEqual(audit.audit(*fixture())['status'], 'PASS_METADATA_ONLY_NOT_RELEASE')

    def test_duplicate_task_and_premature_release_rejected(self):
        args = fixture(); draft = copy.deepcopy(args[0]); draft['rows'][0] = copy.deepcopy(draft['rows'][1]); args[0] = draft
        result = audit.audit(*args)
        self.assertEqual(result['status'], 'FAIL')
        self.assertTrue(any('duplicate task' in x for x in result['problems']))
        args = fixture(); args[0]['rows'][0]['source_hash'] = 'f'*64
        self.assertTrue(any('nonnull release hashes' in x for x in audit.audit(*args)['problems']))

    def test_failed_config_and_missing_guide_rejected(self):
        args = fixture(); args[2]['rows'][0]['status'] = 'FAIL'; args[5]['capture_summary']['t04']['actual'] = 254
        result = audit.audit(*args)
        self.assertTrue(any('config receipt row' in x for x in result['problems']))
        self.assertTrue(any('derived-guide coverage' in x for x in result['problems']))

    def test_mutated_component_source_rejected(self):
        args = fixture(); args[3]['sources']['route_adapter']['sha256'] = '0'*64
        self.assertTrue(any('route_adapter: source hash' in x for x in audit.audit(*args)['problems']))


if __name__ == '__main__': unittest.main()
