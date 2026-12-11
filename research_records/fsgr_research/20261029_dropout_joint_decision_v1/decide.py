from pathlib import Path
import datetime,hashlib,json,statistics,subprocess,sys
from dropout_screen import screen

ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=read(ROOT/'PLAN.json')
receipt=read(ROOT/'execution.json')
for name,digest in receipt['input_sha256'].items():
    if sha(ROOT/name)!=digest:raise RuntimeError('Joint decision source/plan changed')
if sha(ROOT/'dropout_screen.py')!=plan['screen_sha256']:raise RuntimeError('Screen source changed')
if (ROOT/'DECISION.json').exists():raise RuntimeError('Preserve existing decision; no duplicate release')
rows=[];sources=[];issues=[];parameters=None;targets=None;metrics={}
for key in ['original','attribution']:
    stage=Path(plan[key]);p=read(stage/'PLAN.json');receipt=read(stage/'execution.json')
    if sha(stage/'PLAN.json')!=receipt['plan_sha256']:raise RuntimeError('Frozen study plan changed')
    for seed,case in p['cases'].items():
        if sha(Path(case)/'spec.json')!=p['case_spec_sha256'][seed]:raise RuntimeError('Frozen case spec changed')
    if p['protocol']!='heldout' or p['training_count']!=85 or p['reporting_test_scored']:raise RuntimeError('Unexpected exposure protocol')
    for name,digest in p['source_sha256'].items():
        if sha(stage/'source'/name)!=digest:raise RuntimeError('Frozen study source changed')
    for task in p['tasks']:
        directory=Path(task['case'])/task['arm'];m=directory/'validation/metrics_dreamsim.json';a=directory/'component_audit.json'
        if not m.exists() or not a.exists() or list(directory.glob('*FAILURE.json')):
            issues.append(dict(task=task,issue='Missing/failed final endpoint'));continue
        metric,audit=read(m),read(a);drop=read(directory/'DROPOUT_AUDIT.json')
        if (audit['status']!='passed' or audit['iterations']!=30000 or metric['num_images']!=5 or metric['reporting_test_scored']
                or audit['teacher_cache']['validation_reporting_intentionally_in_training']):
            raise RuntimeError('Endpoint protocol differs from the declared design')
        active=bool(p['arms'][task['arm']]['dropout'])
        if drop['active_training_renders']!=(28999 if active else 0) or (active and not drop['full_probability_seen']):
            raise RuntimeError('Dropout did not execute the declared schedule')
        weights=metric['dreamsim_source']['parameter_sha256']
        if parameters is not None and parameters!=weights:raise RuntimeError('DreamSim weights differ across methods')
        parameters=weights;gt={v['image_stem']:v['ground_truth_sha256'] for v in metric['per_image']}
        if targets is not None and gt!=targets:raise RuntimeError('Methods scored different reference pixels')
        targets=gt
        for v in metric['per_image']:
            for kind,key_name in [('gt','ground_truth_sha256'),('pred','prediction_sha256')]:
                if sha(directory/'validation/pairs'/f'{kind}_{v["image_stem"]}.png')!=v[key_name]:raise RuntimeError('Scored image changed')
        for path in [m,a,directory/'DROPOUT_AUDIT.json']:sources.append(dict(path=str(path),sha256=sha(path)))
        rows.append(dict(seed=task['seed'],arm=task['arm'],dreamsim=metric['aggregate']['dreamsim'],aggregate=metric['aggregate'],
            per_image=metric['per_image'],gaussians=audit['final_gaussians'],seconds=audit['seconds']))
        metrics[(task['seed'],task['arm'])]=sha(m)
crops=[]
for stage_name in plan['crop_stages']:
    path=Path(stage_name)/'ROI_RESULTS.json'
    if not path.exists():issues.append(dict(issue='Missing fixed-crop results',path=str(path)));continue
    d=read(path)
    if d['completed']!=d['expected']:issues.append(dict(issue='Incomplete crop endpoints',path=str(path)));continue
    if d['reporting_test_scored'] or d['human_verified'] or d['metric_provenance']['dreamsim_parameter_sha256']!=parameters:
        raise RuntimeError('Crop protocol or DreamSim weights differ')
    for r in d['rows']:
        task=r['task'];key=task['seed'],task['arm']
        if metrics.get(key)!=r['source_metric_sha256']:raise RuntimeError('Crop endpoint differs from whole-image endpoint')
    crops+=d['rows'];sources.append(dict(path=str(path),sha256=sha(path)))
decision=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,crop_rows=crops,
    sources=sources,reporting_test_scored=False,publication_readiness='Requires independent scientific review and confirmation',
    automatic_publication_decision=False)
if issues:
    decision.update(status='incomplete_no_new_stage_released',issues=issues)
else:
    result=screen(rows);decision['screen']=result
    regional=[]
    for control in ['drop_zero','drop_zero_repeat']:
        per=[]
        for seed in [42,43,44]:
            value=lambda arm:next(r['aggregate']['dreamsim'] for r in crops if r['task']['seed']==seed and r['task']['arm']==arm)
            per.append(value('attention_error_drop')-value(control))
        regional.append(dict(control=control,seed_deltas=per,mean_delta=statistics.mean(per),seeds_improved=sum(v<0 for v in per)))
    decision['exploratory_regional_screen']=dict(contrasts=regional,
        passed=all(c['mean_delta']<0 and c['seeds_improved']>=2 for c in regional),human_importance_claim=False)
    next_key='transport' if result['eligible_for_locked_transport'] else 'fallback'
    stage=Path(plan[next_key]);next_plan=stage/'PLAN.json'
    if not next_plan.exists():
        decision.update(status='next_stage_preparation_missing_no_release',selected_next_stage=next_key)
    else:
        frozen=read(next_plan);e=read(stage/'execution.json')
        if e['jobs']:raise RuntimeError('Next study already submitted; do not release duplicates')
        if sha(next_plan)!=e['plan_sha256']:raise RuntimeError('Prepared next plan changed')
        for name,digest in frozen['source_sha256'].items():
            if sha(stage/'source'/name)!=digest:raise RuntimeError('Prepared next source changed')
        if (frozen['training_count'],frozen['validation_count'],frozen['reporting_count'])!=((255,15,30) if next_key=='transport' else (85,5,10)):
            raise RuntimeError('Next capture exposure counts differ')
        entry='dropout_transport_study.py' if next_key=='transport' else 'consistency_attention_study.py'
        command=[plan['python'],str(stage/'source/scripts'/entry),'--submit','--plan',str(next_plan)]
        # Preserve the assessment before the external scheduler mutation. A
        # failed submit cannot silently rerun the scientific decision.
        decision.update(status='selected_next_correctness_stage',selected_next_stage=next_key,
            selected_next_plan_sha256=sha(next_plan),release_command=command)
        (ROOT/'PRE_RELEASE_DECISION.json').write_text(json.dumps(decision,indent=2)+'\n')
        process=subprocess.run(command,text=True,capture_output=True)
        decision.update(status='next_correctness_stage_released' if process.returncode==0 else 'next_stage_submit_failed',
            release_returncode=process.returncode,release_stdout=process.stdout,release_stderr=process.stderr,
            next_stage_receipt=read(stage/'execution.json'))
(ROOT/'DECISION.json').write_text(json.dumps(decision,indent=2)+'\n')
lines=['# Completed dropout interaction and attribution decision','',decision['created_utc'],'',
    'This is a validation-selected screen for the next fixed experiment, not a publication decision. Reporting views remain unscored.','',
    'Status: '+decision['status'],'','| Seed | Method | DreamSim | PSNR | SSIM | LPIPS | Gaussians |','|---|---|---:|---:|---:|---:|---:|']
for r in rows:
    a=r['aggregate'];lines.append(f'| {r["seed"]} | {r["arm"]} | {a["dreamsim"]:.6f} | {a["psnr"]:.3f} | {a["ssim"]:.4f} | {a["lpips"]:.4f} | {r["gaussians"]:,} |')
if 'screen' in decision:
    lines+=['','Eligible for locked t04 transport: '+str(decision['screen']['eligible_for_locked_transport'])+'.',
        'Exploratory fixed-crop screen: '+str(decision['exploratory_regional_screen']['passed'])+'. No human importance or readability claim.',
        'Selected next stage: '+decision['selected_next_stage']+'. All controls, per-view regressions and failures remain in DECISION.json.']
(ROOT/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(status=decision['status'],selected=decision.get('selected_next_stage'),complete=len(rows))))
