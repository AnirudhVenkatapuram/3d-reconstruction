"""Read-only candidate A1 gate verifier. No submission and no release authority.

This draft consumes future master-authored evidence metadata, not metric files
or images. Its schema is provisional until corresponding evidence exists.
"""
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import sys

HEX = re.compile(r'^[0-9a-f]{64}$')
ARMS = ('N', 'Z', 'C00', 'C10', 'C01', 'C11')
SELECTED = ('N', 'C00', 'C10', 'C11')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def ref(record, label):
    if not isinstance(record, dict) or not HEX.fullmatch(str(record.get('sha256', ''))):
        raise ValueError(f'{label}: missing SHA-256 pin')
    path = Path(record['path'])
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f'{label}: missing absolute regular file')
    if sha(path) != record['sha256']:
        raise ValueError(f'{label}: digest mismatch')
    return read(path)


def decimal(value, label):
    try: result = Decimal(str(value))
    except (InvalidOperation, ValueError): raise ValueError(f'{label}: invalid decimal')
    if not result.is_finite() or result < 0:
        raise ValueError(f'{label}: not finite and nonnegative')
    return result


def task_id(phase, cap, seed, repeat, arm):
    return f'{phase}_{cap}_s{seed}_r{repeat}_{arm}_off_splatfacto_vggt'


def validate(lock_path, expected_lock_sha):
    issues = []
    def require(condition, message):
        if not condition: issues.append(message)
    try:
        if not HEX.fullmatch(str(expected_lock_sha)) or sha(lock_path) != expected_lock_sha:
            raise ValueError('externally supplied lock digest missing or mismatched')
        lock = read(lock_path)
        require(lock.get('status') == 'FROZEN_CANDIDATE', 'A1 lock must be frozen before evaluation')
        stage = lock.get('release_stage')
        require(stage in ('probe', 'array'), 'release stage must be probe or array')
        refs = lock['evidence']
        b6 = ref(refs['b6_decision'], 'B6 decision')
        b2 = ref(refs['b2_audit'], 'B2 audit')
        gate = ref(refs['validation_gate'], 'validation gate')
        exposure = ref(refs['exposure_audit'], 'exposure audit')
        budget = ref(refs['budget_accounting'], 'budget accounting')
        settings = ref(refs['evaluation_spec'], 'evaluation spec')
        inputs = ref(refs['input_verification'], 'input verification')
        require(b6.get('phase') == 'B6' and b6.get('status') == 'COMPLETE' and
                b6.get('b2_audit_sha256') == refs['b2_audit']['sha256'] and
                b6.get('terminal_outcome') in ('SUPPORTED_EXPLANATION','SCOPED_FINDING','NO_NEW_EXPLANATION',
                    'INCONCLUSIVE_PRECISION','INFRASTRUCTURE_OR_DATA_GAP'), 'B6 terminal decision is missing')
        require(b2.get('phase') == 'B2' and b2.get('status') == 'PASS' and b2.get('correctness_passed') is True,
                'B2 correctness or scientific audit is incomplete')
        expected_b2 = {task_id('B2',c,s,r,a) for c in ('t02','t04') for s in (42,43)
                       for r in (0,1) for a in ARMS}
        source_rows = b2['tasks']
        source_index = {x['task_id']: x for x in source_rows}
        require(len(source_index) == len(source_rows) == 48 and set(source_index) == expected_b2,
                'B2 must account for the full 48-task discovery matrix')
        require(all(x.get('accounting_state') == 'COMPLETED' and x.get('exit_code') == '0:0' and
                    x.get('audit_status') == 'PASS' for x in source_rows), 'B2 contains failed/incomplete tasks')
        require(gate.get('status') == 'PASS' and gate.get('b2_audit_sha256') == refs['b2_audit']['sha256'] and
                gate.get('metric') == 'DreamSim' and gate.get('candidate') == 'C10' and
                gate.get('comparator') == 'N' and str(gate.get('threshold')) == '0.005' and
                gate.get('repeat_averaged_within_seed') is True and gate.get('seed_ids') == [42,43] and
                gate.get('repeat_ids') == [0,1] and gate.get('per_capture_passed') == {'t02':True,'t04':True} and
                gate.get('c00_c11_comparisons_reported') is True, 'C10 validation-screen decision is incomplete')
        require(exposure.get('status') == 'PASS' and exposure.get('fitting_reporting_overlap') == 0 and
                exposure.get('teacher_reporting_overlap') == 0 and exposure.get('history_disclosed') is True and
                exposure.get('historical_target_included_training_disclosed') is True and
                exposure.get('calibration_exposure_disclosed') is True, 'exposure protections or disclosure missing')
        require(settings.get('status') == 'FROZEN' and settings.get('reporting_counts') == {'t02':10,'t04':30} and
                settings.get('metric_primary') == 'DreamSim' and settings.get('test_view_fitting') is False and
                settings.get('test_view_teacher_context') is False and settings.get('new_target_dependent_evaluation_fitting') is False,
                'evaluation settings do not meet frozen restrictions')
        # Existing calibration may be target-assisted and disclosed; only new
        # target-dependent fitting/optimization during evaluation is forbidden.
        hashes = settings.get('artifact_hashes', {})
        require(set(hashes) == {'reporting_ids','masks','scoring_source','metric_environment'} and
                all(HEX.fullmatch(str(value)) for value in hashes.values()), 'evaluation artifact hashes are not pinned')
        artifact_files = settings.get('artifact_files', {})
        if set(artifact_files) != {'reporting_ids','masks','scoring_source','metric_environment'}:
            issues.append('evaluation metadata and scoring-source file references are incomplete')
        else:
            for kind, record in artifact_files.items():
                path = Path(record.get('path', ''))
                suffix = '.py' if kind == 'scoring_source' else '.json'
                if (not path.is_absolute() or path.suffix != suffix or not path.is_file() or
                    record.get('sha256') != hashes.get(kind) or sha(path) != hashes.get(kind)):
                    issues.append(f'{kind}: metadata or scoring-source file hash mismatch')
        require(inputs.get('status') == 'PASS' and inputs.get('evaluation_spec_sha256') == refs['evaluation_spec']['sha256'] and
                inputs.get('exposure_audit_sha256') == refs['exposure_audit']['sha256'] and
                inputs.get('artifact_hashes_verified') == hashes and
                inputs.get('all_reporting_ids_and_masks_verified') is True and
                inputs.get('source_environment_and_script_verified') is True and
                inputs.get('current_fitting_and_teacher_exclusion_verified') is True,
                'evaluation input/source/exposure audit is incomplete')
        require(budget.get('status') == 'FINAL_ACCOUNTED' and budget.get('all_project_gpu_jobs_included') is True and
                budget.get('scheduler_inventory_verified_clear') is True,
                'budget or current scheduler accounting incomplete')
        b6_hours = decimal(budget['b6_allocated_gpu_hours'], 'B6 GPU hours')
        all_hours = decimal(budget['overall_allocated_gpu_hours'], 'overall GPU hours')
        prior_a1 = decimal(budget['prior_a1_allocated_gpu_hours'], 'prior A1 GPU hours')
        requested = decimal(lock['requested_a1_gpu_hours'], 'requested A1 GPU hours')
        if stage == 'array':
            probe = ref(refs['evaluation_probe'], 'evaluation probe')
            require(probe.get('phase') == 'A1_EVAL_ONLY' and probe.get('status') == 'PASS' and
                    probe.get('gpu_model') == 'NVIDIA RTX A6000' and
                    probe.get('evaluation_spec_sha256') == refs['evaluation_spec']['sha256'] and
                    probe.get('checkpoint_unchanged') is True and probe.get('no_target_teacher') is True and
                    probe.get('no_target_fitting') is True and probe.get('metric_environment_verified') is True and
                    bool(probe.get('slurm_id')) and probe.get('accounting_state') == 'COMPLETED' and
                    decimal(probe.get('allocated_gpu_hours'), 'probe GPU hours') <= prior_a1,
                    'evaluation-only GPU probe is incomplete or unaccounted')
        require(requested > 0 and prior_a1 + requested <= 4 and b6_hours + prior_a1 + requested <= 6 and
                all_hours + requested <= 324, 'requested GPU allowance exceeds a shared cap')
        require(b6_hours + prior_a1 <= all_hours, 'accounting subtotals exceed overall total')
        rows = lock['rows']
        expected_a1 = {task_id('A1',c,s,r,a) for c in ('t02','t04') for s in (42,43)
                       for r in (0,1) for a in SELECTED}
        rows_by_id = {x['task_id']: x for x in rows}
        require(len(rows_by_id) == len(rows) == 32 and set(rows_by_id) == expected_a1,
                'A1 task matrix must contain exactly 32 fixed identities')
        for row in rows:
            tid = row['task_id']
            expected_source = 'B2_' + tid[3:] if tid.startswith('A1_') else ''
            src = source_index.get(expected_source, {})
            if row.get('source_B2_task_id') != expected_source:
                issues.append(f'{tid}: B2 task mapping differs')
            digest = row.get('source_checkpoint_sha256')
            path = Path(row.get('source_checkpoint_path', ''))
            if not HEX.fullmatch(str(digest)) or digest != src.get('checkpoint_sha256') or not path.is_absolute() or not path.is_file():
                issues.append(f'{tid}: checkpoint identity missing or inconsistent')
            elif sha(path) != digest:
                issues.append(f'{tid}: checkpoint bytes changed')
            if row.get('input_verification_sha256') != refs['input_verification']['sha256'] or row.get('evaluation_spec_sha256') != refs['evaluation_spec']['sha256']:
                issues.append(f'{tid}: locked input or evaluation spec differs')
        if lock.get('scientific_new_fits') != 0:
            issues.append('A1 must not add new training fits')
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
        issues.append(f'invalid or missing evidence: {type(exc).__name__}: {exc}')
    return {'status':'CANDIDATE_CHECK_PASS_NEEDS_MASTER_DECISION' if not issues else 'FAIL_CLOSED',
            'issues':issues, 'release_authority':False, 'gpu_submitted':False}


def main():
    if len(sys.argv) != 4:
        raise SystemExit('usage: validator.py LOCK_JSON EXPECTED_LOCK_SHA256 NEW_RECEIPT_JSON')
    result = validate(Path(sys.argv[1]), sys.argv[2])
    with Path(sys.argv[3]).open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    if result['issues']: raise SystemExit(1)


if __name__ == '__main__': main()
