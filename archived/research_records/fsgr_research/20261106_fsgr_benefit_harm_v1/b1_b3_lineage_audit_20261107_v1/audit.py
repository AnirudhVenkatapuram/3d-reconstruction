"""CPU-only B3 planning/config-source consistency audit; never a release.

Checks existing metadata and source hashes without reading image pixels,
metrics, checkpoint payloads or starting a trainer.  The 40 old config rows
exercise an older B2-derived constructor and stand-in B3 strategy; they do not
validate the current provider or actual restored state.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHASES = {'C00', 'C10', 'C01', 'C11', 'CS'}
SCENES = {'t02', 't04'}
SEEDS = {42, 43}
CONTEXTS = {'aligned', 'shifted'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(row):
    return (row['scene'], row['seed'], row['arm'], row['context'])


def audit(draft, ledger, config_receipt, source_spec, discover, guides):
    problems = []
    expected = {(c, s, a, m) for c in SCENES for s in SEEDS for a in PHASES for m in CONTEXTS}
    def check(condition, error):
        if not condition:
            problems.append(error)

    rows = draft.get('rows', [])
    ledger_rows = [x for x in ledger.get('rows', []) if x.get('phase') == 'B3']
    receipt_rows = config_receipt.get('rows', [])
    draft_keys = [identity(x) for x in rows]
    ledger_keys = [identity(x) for x in ledger_rows]
    receipt_keys = [(x['capture'], x['seed'], x['arm'], x['context']) for x in receipt_rows]
    for label, keys in [('draft', draft_keys), ('ledger', ledger_keys), ('config receipt', receipt_keys)]:
        check(len(keys) == 40 and len(set(keys)) == 40 and set(keys) == expected,
              f'{label}: unexpected, missing or duplicate task identities')
    check(draft.get('status') == 'DRAFT_NOT_FROZEN_NOT_RELEASED' and draft.get('release_authority') is False,
          'B3 draft does not refuse release')
    check(config_receipt.get('job_id') == '22613581' and config_receipt.get('status') == 'PASS',
          'B3 CPU configuration receipt is not the expected completed pass')
    check(all(x.get('status') == 'PASS' and x.get('returncode') == 0 and not x.get('issues') for x in receipt_rows),
          'at least one B3 config receipt row is not a pass')
    check(all(x.get('status') == 'NOT_RELEASED' and x.get('release_authority') is False and
              all(x.get(k) is None for k in ('source_hash', 'input_hash', 'child_spec_hash')) for x in rows),
          'a planning row is falsely released or has nonnull release hashes')
    planned = {identity(row): row['task_id'] for row in ledger_rows}
    check(all(planned.get(identity(row)) == row.get('task_id') for row in rows),
          'B3 task IDs differ between draft and planning ledger')
    source_checks = {}
    for name, item in source_spec.get('sources', {}).items():
        path = Path(item['path'])
        actual = sha(path)
        source_checks[name] = {'path': str(path), 'expected': item['sha256'], 'actual': actual}
        check(actual == item['sha256'], f'{name}: source hash mismatch')
    required = {'provider_c','driver','fit_core','resource','half_shift','map_training','route_contract',
                'route_adapter','catalog','runtime_binding','teacher_guard','priority','attestation','teacher_attest'}
    check(set(source_checks) == required, 'B3 provider source registry differs from expected components')
    check(source_spec.get('status') == 'CPU_SOURCE_CANDIDATE_NOT_RELEASE', 'source spec incorrectly claims release')
    check(discover.get('status') == 'PASS' and discover.get('teacher_match') is True,
          'discovery input receipt not passing')
    check(guides.get('status') == 'PASS', 'derived-guide receipt not passing')
    for scene, expected_count in [('t02', 85), ('t04', 255)]:
        d = discover.get('scene_summary', {}).get(scene, {})
        g = guides.get('capture_summary', {}).get(scene, {})
        check(d.get('status') == 'PASS' and d.get('train_rgb_count') == expected_count and
              d.get('token_cache_count') == expected_count and not d.get('issues'), f'{scene}: discovery coverage')
        check(g.get('actual') == expected_count and g.get('expected') == expected_count and
              not g.get('issues'), f'{scene}: derived-guide coverage')
    recipe = draft.get('shared_recipe', {})
    check(recipe.get('beta') == 1e-5 and recipe.get('feature_period_steps') == 1 and
          recipe.get('growth_map_strength') == .25 and recipe.get('algorithmic_max_gaussians') == 0 and
          recipe.get('population_resource_abort') == 5000000, 'recipe differs from B3 plan')
    check(draft.get('budget', {}).get('phase_gpu_hours') == 44 and
          draft.get('budget', {}).get('preparation_and_correctness_gpu_hours') == 4,
          'B3 planning caps differ')
    check('no CS map-off discovery estimate' in draft.get('reuse', ''), 'CS map-off absence not recorded')
    return {'status': 'PASS_METADATA_ONLY_NOT_RELEASE' if not problems else 'FAIL',
            'problems': problems, 'expected_rows': 40, 'sources': source_checks,
            'limitations': ['B3 config receipt validates a prior constructor and synthetic strategy; it does not validate this provider.',
                            'No live source/import composition, actual teacher/geometry, restored trainer, CUDA, metric or timing was tested.',
                            'All B3 source/input/spec row hashes and master release remain unset.']}


if __name__ == '__main__':
    def load(path): return json.loads(Path(path).read_text())
    draft = load(ROOT/'b1_b3_child_spec_draft_20261107_v1/B3_CHILD_SPEC_DRAFT.json')
    result = audit(draft, load(ROOT/'PLANNED_TASKS_v1.json'),
                   load(ROOT/'b1_master_20261107_v2/B3_CONFIG_RECEIPT_22613581.json'),
                   load(ROOT/'b1_b3_reconciled_provider_20261107_v2/SOURCE_SPEC.json'),
                   load(ROOT/'b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json'),
                   load(ROOT/'b1_master_20261107_v2/GUIDE_RECEIPT_22611778.json'))
    result['input_sha256'] = {str(p): sha(p) for p in [
        ROOT/'b1_b3_child_spec_draft_20261107_v1/B3_CHILD_SPEC_DRAFT.json', ROOT/'PLANNED_TASKS_v1.json',
        ROOT/'b1_master_20261107_v2/B3_CONFIG_RECEIPT_22613581.json',
        ROOT/'b1_b3_reconciled_provider_20261107_v2/SOURCE_SPEC.json',
        ROOT/'b1_master_20261107_v2/DISCOVERY_AUDIT_RECEIPT_22611991.json',
        ROOT/'b1_master_20261107_v2/GUIDE_RECEIPT_22611778.json']}
    output = Path(__file__).resolve().parent/'RESULT.json'
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(result['status'], len(result['problems']))
    if result['problems']: raise SystemExit(1)
