"""Checks B3 draft geometry and refuses null release hashes; never releases."""
import hashlib
import json
from pathlib import Path
import re
import sys


def validate(spec, *, release=False, check_evidence=True):
    issues=[];rows=spec.get('rows',[])
    expected={(c,s,0,a,m) for c in ('t02','t04') for s in (42,43)
              for a in ('C00','C10','C01','C11','CS') for m in ('aligned','shifted')}
    actual={(x.get('scene'),x.get('seed'),x.get('repeat'),x.get('arm'),x.get('context')) for x in rows}
    if spec.get('phase')!='B3' or spec.get('fit_count')!=40 or len(rows)!=40 or len(actual)!=40 or actual!=expected:
        issues.append('B3 matrix must have 40 distinct fixed cells')
    if len({x.get('task_id') for x in rows})!=40:
        issues.append('B3 task IDs must be unique')
    for row in rows:
        expected_id=(f"B3_{row.get('scene')}_s{row.get('seed')}_r{row.get('repeat')}_"
                     f"{row.get('arm')}_{row.get('context')}_splatfacto_vggt")
        if row.get('task_id')!=expected_id:issues.append(f'wrong task ID: {expected_id}')
        if row.get('phase')!='B3' or row.get('engine')!='splatfacto' or row.get('objective')!='vggt':
            issues.append(f'wrong task metadata: {expected_id}')
        if row.get('fit_gpu_hour_ceiling')!=1:issues.append(f'wrong fit cap: {expected_id}')
        if release:
            for field in ('source_hash','input_hash','child_spec_hash'):
                if not re.fullmatch(r'[0-9a-f]{64}',str(row.get(field,''))):
                    issues.append(f'{expected_id}: missing/invalid release {field}')
    budget=spec.get('budget',{})
    if (budget.get('phase_gpu_hours')!=44 or budget.get('preparation_and_correctness_gpu_hours')!=4 or
        budget.get('fit_scoring_gpu_hours')!=40 or budget.get('per_fit_including_scoring_gpu_hours')!=1 or
        budget.get('max_global_project_gpus')!=2):issues.append('B3 budget does not match active plan')
    if check_evidence:
        for name,item in spec.get('evidence',{}).items():
            path=Path(item.get('path',''))
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item.get('sha256'):
                issues.append(f'evidence digest mismatch: {name}')
        ledger=spec.get('planned_ledger',{});p=Path(ledger.get('path',''))
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=ledger.get('sha256'):
            issues.append('planned ledger digest mismatch')
    if release:
        # Hash syntax alone is never sufficient to authorize the research phase.
        if spec.get('status')!='FROZEN_AND_GATE_PASSED' or spec.get('release_authority') is not True:
            issues.append('B3 is not frozen and has no master release decision')
    elif spec.get('status')!='DRAFT_NOT_FROZEN_NOT_RELEASED' or spec.get('release_authority') is not False:
        issues.append('draft must explicitly remain unreleased')
    return issues


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ('draft','release-check'):
        raise SystemExit('usage: validate_draft.py draft|release-check SPEC_JSON')
    spec=json.loads(Path(sys.argv[2]).read_text())
    issues=validate(spec,release=sys.argv[1]=='release-check')
    print(json.dumps({'mode':sys.argv[1],'status':'FAIL' if issues else 'PASS_STRUCTURE_ONLY',
                      'issue_count':len(issues),'issues':issues,'release_authority':False},indent=2))
    if issues:raise SystemExit(1)
