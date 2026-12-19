"""Structural draft checks; no release authority and no scientific outputs."""
import hashlib
import json
from pathlib import Path
import re
import sys
from build_drafts import expected


def validate(spec, *, release=False, check_evidence=True):
    issues=[];phase=spec.get('phase');rows=spec.get('rows',[])
    if phase not in ('B4','B5'):return ['unknown phase']
    cells={(x.get('scene'),x.get('seed'),x.get('repeat'),x.get('arm'),x.get('context'),x.get('engine'),x.get('objective')) for x in rows}
    want=expected(phase);n=132 if phase=='B4' else 80
    if spec.get('fit_count')!=n or len(rows)!=n or len(cells)!=n or cells!=want:
        issues.append(f'{phase} matrix must have exactly {n} fixed cells')
    if len({x.get('task_id') for x in rows})!=n:issues.append(f'{phase} task IDs must be unique')
    for row in rows:
        tid=(f"{phase}_{row.get('scene')}_s{row.get('seed')}_r{row.get('repeat')}_"
             f"{row.get('arm')}_{row.get('context')}_{row.get('engine')}_{row.get('objective')}")
        if row.get('task_id')!=tid or row.get('phase')!=phase:issues.append(f'{tid}: wrong identity')
        if row.get('fit_gpu_hour_ceiling')!=1:issues.append(f'{tid}: wrong fit cap')
        if release:
            for key in ('source_hash','input_hash','child_spec_hash'):
                if not re.fullmatch(r'[0-9a-f]{64}',str(row.get(key,''))):
                    issues.append(f'{tid}: missing/invalid release {key}')
    b=spec.get('budget',{});ceiling,prep,fit=(138,6,132) if phase=='B4' else (84,4,80)
    if (b.get('phase_gpu_hours'),b.get('preparation_correctness_gpu_hours'),b.get('fits_scoring_gpu_hours'),
        b.get('per_fit_including_scoring_gpu_hours'),b.get('max_global_project_gpus'))!=(ceiling,prep,fit,1,2):
        issues.append(f'{phase} budget differs from active plan')
    family=spec.get('analysis_family',{})
    if family.get('five_contrasts')!=['D','E_off','E_aligned','R_aligned','K_aligned']:
        issues.append('prespecified five-contrast family differs')
    interval=family.get('default_intervals','')
    if phase=='B4' and interval!='simultaneous 95% family via five Bonferroni 99% paired scene-level t intervals, df=5':
        issues.append('B4 six-scene interval family differs')
    if phase=='B5' and interval!='descriptive per-scene/seed directions and magnitudes only; no new scene-population inference':
        issues.append('B5 must use descriptive per-scene/seed transfer without population inference')
    if spec.get('primary_heldout_metric')!='DreamSim per-run heldout mean, lower is better':
        issues.append('primary endpoint differs')
    if phase=='B5':
        panels=spec.get('panels',{})
        if (panels.get('A',{}).get('engine'),panels.get('A',{}).get('objective'),
            panels.get('B',{}).get('engine'),panels.get('B',{}).get('objective'))!=(
                'standalone','vggt','splatfacto','lpips_alex'):
            issues.append('implementation and objective panels are confounded or changed')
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
            issues.append(f'{phase} is not frozen and has no master release decision')
    elif spec.get('status')!='DRAFT_NOT_FROZEN_NOT_RELEASED' or spec.get('release_authority') is not False:
        issues.append('draft must explicitly remain unreleased')
    return issues


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ('draft','release-check'):
        raise SystemExit('usage: validate_drafts.py draft|release-check SPEC_JSON')
    spec=json.loads(Path(sys.argv[2]).read_text())
    issues=validate(spec,release=sys.argv[1]=='release-check')
    print(json.dumps({'mode':sys.argv[1],'phase':spec.get('phase'),'status':'FAIL' if issues else 'PASS_STRUCTURE_ONLY',
                      'issue_count':len(issues),'issues':issues,'release_authority':False},indent=2))
    if issues:raise SystemExit(1)
