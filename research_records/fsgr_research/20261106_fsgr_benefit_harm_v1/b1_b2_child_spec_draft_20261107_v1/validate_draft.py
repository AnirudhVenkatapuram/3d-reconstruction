"""Check B2 planning structure and refuse missing release hashes; no release."""
import hashlib
import json
from pathlib import Path
import re
import sys
from build_draft import expected


def validate(spec,*,release=False,check_evidence=True):
    issues=[];rows=spec.get('rows',[])
    cells={(x.get('scene'),x.get('seed'),x.get('repeat'),x.get('arm'),x.get('context'),x.get('engine'),x.get('objective')) for x in rows}
    if spec.get('phase')!='B2' or spec.get('fit_count')!=48 or len(rows)!=48 or len(cells)!=48 or cells!=expected():
        issues.append('B2 must contain exactly 48 fixed factorial cells')
    if len({r.get('task_id') for r in rows})!=48:issues.append('B2 task IDs must be unique')
    for row in rows:
        tid=(f"B2_{row.get('scene')}_s{row.get('seed')}_r{row.get('repeat')}_"
             f"{row.get('arm')}_off_splatfacto_vggt")
        if row.get('task_id')!=tid or row.get('phase')!='B2':issues.append(f'{tid}: wrong identity')
        if row.get('fit_gpu_hour_ceiling')!=1:issues.append(f'{tid}: wrong per-fit cap')
        if release:
            for key in ('source_hash','input_hash','child_spec_hash'):
                if not re.fullmatch(r'[0-9a-f]{64}',str(row.get(key,''))):
                    issues.append(f'{tid}: missing/invalid release {key}')
    b=spec.get('budget',{})
    if (b.get('phase_gpu_hours'),b.get('preparation_and_correctness_gpu_hours'),b.get('fit_scoring_gpu_hours'),
        b.get('per_fit_including_scoring_gpu_hours'),b.get('max_global_project_gpus'))!=(52,4,48,1,2):
        issues.append('B2 budget differs from active plan')
    recipe=spec.get('shared_recipe',{})
    if recipe.get('beta')!=1e-5 or recipe.get('feature_period_steps')!=1 or recipe.get('saliency_weighted_rgb') is not False or recipe.get('dropout') is not False:
        issues.append('feature recipe differs from draft')
    if recipe.get('algorithmic_max_gaussians')!=0 or recipe.get('population_resource_abort')!=5000000:
        issues.append('resource abort/algorithmic cap distinction invalid')
    if check_evidence:
        for name,item in spec.get('evidence',{}).items():
            path=Path(item.get('path',''))
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item.get('sha256'):
                issues.append(f'evidence digest mismatch: {name}')
        ledger=spec.get('planned_ledger',{});path=Path(ledger.get('path',''))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=ledger.get('sha256'):
            issues.append('planned ledger digest mismatch')
    if release:
        if spec.get('status')!='FROZEN_AND_GATE_PASSED' or spec.get('release_authority') is not True:
            issues.append('B2 is not frozen and has no master release decision')
    elif spec.get('status')!='DRAFT_NOT_FROZEN_NOT_RELEASED' or spec.get('release_authority') is not False:
        issues.append('draft must explicitly remain unreleased')
    return issues


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ('draft','release-check'):
        raise SystemExit('usage: validate_draft.py draft|release-check SPEC_JSON')
    spec=json.loads(Path(sys.argv[2]).read_text());issues=validate(spec,release=sys.argv[1]=='release-check')
    print(json.dumps({'mode':sys.argv[1],'status':'FAIL' if issues else 'PASS_STRUCTURE_ONLY',
                      'issue_count':len(issues),'issues':issues,'release_authority':False},indent=2))
    if issues:raise SystemExit(1)
