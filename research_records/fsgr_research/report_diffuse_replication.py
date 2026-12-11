"""Collect every predeclared branch and audit paired continuation integrity."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import statistics
import subprocess
import sys

def main():
    run=Path(sys.argv[1]);plan=json.loads((run/'protocol.json').read_text())
    report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'complete':True,'integrity':{},'rows':[],'scene_results':{},'protocol':plan}
    values={}
    for cell in plan['cells']:
        directory=Path(cell['run']);key=f"{cell['scene']}_seed{cell['seed']}"
        spec=json.loads((directory/'spec.json').read_text())
        checks={'source_immutable':all(hashlib.sha256((directory/'source'/p).read_bytes()).hexdigest()==d for p,d in spec['source_sha256'].items())}
        baseline={split:json.loads((directory/'audit'/(split+'.json')).read_text()) for split in ['val','test']} if (directory/'audit/test.json').exists() else None
        checks['baseline_complete']=baseline is not None
        if not baseline:
            report['complete']=False;report['integrity'][key]=checks;continue
        order=None;geometry=None
        for name in plan['variants']:
            branch=directory/name
            try:
                training=json.loads((branch/'training.json').read_text())
                metrics={split:json.loads((branch/(split+'.json')).read_text()) for split in ['val','test']}
            except (FileNotFoundError,json.JSONDecodeError) as error:
                checks[name+'_complete']=False;report['complete']=False;continue
            log=[(r['step'],r['stem']) for r in training['log']]
            if order is None:order=log;geometry=training['geometry_before']
            checks[name+'_camera_order']=log==order
            checks[name+'_base_geometry']=training['geometry_before']==geometry
            checks[name+'_steps']=training['start_step']==30000 and training['final_step']==30599
            checks[name+'_warm_history']=all(d['step_range']==[30000.,30000.] for d in training['initial_optimizers'].values()) and not training.get('restarted_active_adam',False)
            checks[name+'_seed_and_base']=training['spec']['seed']==spec['seed'] and training['spec']['steps']==spec['steps'] and Path(training['spec']['checkpoint']).resolve()==Path(spec['checkpoint']).resolve()
            checks[name+'_background']=training['fixed_training_background']
            checks[name+'_initial_parity']=training['initial_renderer_parity_max']<=5e-5
            active=training.get('active_parameter_names')
            checks[name+'_active_metadata']=('active_parameter_names' in training or name=='full_native_reference')
            active=set(training['initial_optimizers']) if active is None else set(active)
            checks[name+'_adam_counters']=all(d['step_range'] is not None and
                training['final_optimizers'][p]['step_range']==[x+(600 if p in active else 0) for x in d['step_range']]
                for p,d in training['initial_optimizers'].items())
            if training.get('active_parameter_names') is not None:
                before=training['parameter_hashes_before'];after=training['parameter_hashes_after']
                checks[name+'_frozen_values']=all(before[p]==after[p] for p in before if p not in active)
                checks[name+'_active_values_changed']=all(before[p]!=after[p] for p in active)
            for split,d in metrics.items():
                checks[name+'_'+split+'_views']=d['num_images']==spec['expected_'+split+'_count'] and {r['image_stem'] for r in d['per_image']}=={r['image_stem'] for r in baseline[split]['per_image']}
                checks[name+'_'+split+'_finite']=all(math.isfinite(float(d['aggregate'][m])) for m in ['dreamsim','psnr','ssim','lpips']) and all(math.isfinite(r['dreamsim']) for r in d['per_image'])
            n=training['total_gaussians'];per={'full_native_reference':59,'anchored_reference':56,'native_7_warm':7}[name]
            checks[name+'_capacity']=training['trainable_parameters']==n*per
            report['rows'].append({'scene':cell['scene'],'seed':cell['seed'],'variant':name,
                'validation_dreamsim':metrics['val']['aggregate']['dreamsim'],
                'test_dreamsim':metrics['test']['aggregate']['dreamsim'],'test_psnr':metrics['test']['aggregate']['psnr'],
                'parameters':training['trainable_parameters'],'device':training.get('cuda_device','Not recorded in discovery metadata; do not compare timing'),
                'seconds':training['seconds'],'reused_discovery':bool(cell['reused'])})
            values[(cell['scene'],cell['seed'],name)]=metrics
        report['integrity'][key]=checks
        report['complete'] &= all(checks.values())
    for scene in plan['scenes']:
        expected=[(scene,seed,name) for seed in plan['seeds'] for name in plan['variants']]
        if not all(k in values for k in expected):continue
        means={name:statistics.mean(values[(scene,seed,name)]['val']['aggregate']['dreamsim'] for seed in plan['seeds']) for name in plan['variants']}
        strongest=min(['full_native_reference','anchored_reference'],key=lambda n:means[n])
        base=json.loads((run/f'{scene}_seed42/audit/val.json').read_text())
        frozen=base['aggregate']['dreamsim'];candidate=means['native_7_warm']
        baseline={r['image_stem']:r['dreamsim'] for r in base['per_image']}
        gate={'mean_within_strongest_reference_1pct':candidate<=1.01*means[strongest],
              'mean_retains_95pct_improvement':frozen-candidate>=.95*(frozen-means[strongest])}
        per_seed=[];view_differences={stem:[] for stem in baseline}
        for seed in plan['seeds']:
            cand=values[(scene,seed,'native_7_warm')]['val']
            v={r['image_stem']:r['dreamsim'] for r in cand['per_image']}
            ref={r['image_stem']:r['dreamsim'] for r in values[(scene,seed,strongest)]['val']['per_image']}
            gate[f'seed{seed}_80pct_views_improve']=sum(v[s]<baseline[s] for s in baseline)>=math.ceil(.8*len(baseline))
            gate[f'seed{seed}_no_large_regression']=all(v[s]<=1.05*baseline[s]+.001 for s in baseline)
            per_seed.append({'seed':seed,'candidate_minus_full_native':cand['aggregate']['dreamsim']-values[(scene,seed,'full_native_reference')]['val']['aggregate']['dreamsim'],
                             'candidate_minus_anchored':cand['aggregate']['dreamsim']-values[(scene,seed,'anchored_reference')]['val']['aggregate']['dreamsim']})
            for stem in baseline:view_differences[stem].append(v[stem]-ref[stem])
        view_means={s:statistics.mean(x) for s,x in view_differences.items()}
        loo={s:statistics.mean(x for key,x in view_means.items() if key!=s) for s in view_means}
        report['scene_results'][scene]={'validation_means':means,'frozen_base':frozen,'strongest_reference':strongest,
            'candidate_relative_difference':candidate/means[strongest]-1,'improvement_retained':(frozen-candidate)/(frozen-means[strongest]),
            'paired_seed_differences':per_seed,'mean_per_view_candidate_minus_reference':view_means,
            'leave_one_view_out_mean_differences':loo,'checks':gate,'qualified':all(gate.values())}
    report['qualified_for_efficient_head']=report['complete'] and len(report['scene_results'])==2 and all(d['qualified'] for d in report['scene_results'].values())
    report['interpretation']='Continuation-order replication only. t02 seed42 was discovery; t04 is independent. Native subset controls are not a novel architecture. No speed, compression, or significance claim.'
    (run/'completion_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    submission=json.loads((run/'submission.json').read_text())
    state=subprocess.run(['sacct','-X','-j',','.join(submission['jobs'].values()),'--format=JobID,JobName%48,State,ExitCode','-P'],text=True,capture_output=True).stdout
    lines=['# Paired diffuse-footprint replication','',report['interpretation'],'',
        '| Scene | Seed | Branch | Validation DreamSim | Test DreamSim | Active parameters |',
        '|---|---:|---|---:|---:|---:|']
    for r in report['rows']:
        lines.append(f"| {r['scene']} | {r['seed']} | {r['variant']} | {r['validation_dreamsim']:.7f} | {r['test_dreamsim']:.7f} | {r['parameters']} |")
    lines+=['','Integrity complete: '+str(report['complete']),
        'Qualified for efficient-head development under unchanged quality gates: '+str(report['qualified_for_efficient_head']),
        '',json.dumps(report['scene_results'],indent=2),'','```text',state.rstrip(),'```']
    (run/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (run/'STATUS.md').write_text('Complete; see RESULTS.md and completion_audit.json.\n' if report['complete'] else 'Incomplete or failed; see completion_audit.json and GPU logs.\n')
    print('\n'.join(lines))
    if not report['complete']:raise SystemExit(1)

if __name__=='__main__':main()
