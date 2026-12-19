"""Record the locked rank-guide confirmations, including failures to replicate."""
from pathlib import Path
import hashlib
import json
import sys
from collect_evidence_revision import assess


def collect(root):
    result=dict(status='incomplete',cases=[],positive_method_claim=False,
        scope='Two captures of the same campus; two actual initial training seeds for t02, one for t04. Validation only; no reporting-test selection.')
    lines=['# Locked magnitude-rank confirmation','',result['scope'],'',
        '| Case | Protocol | Native DreamSim | Disabled FSGR | Rank guide | Change vs native | Per-view gate |',
        '|---|---|---:|---:|---:|---:|---|']
    definitions=[('t02 seed42',f'20261027_wriva_guide_placement_{{protocol}}_v2'),
                 ('t04 seed42',f'20261027_wriva_rank_t04_{{protocol}}_v1'),
                 ('t02 seed43',f'20261027_wriva_rank_t02_seed43_{{protocol}}_recovery_v1')]
    for label,template in definitions:
        for protocol in ('reconstruction','heldout'):
            run=root/template.format(protocol=protocol)
            row=dict(case=label,protocol=protocol,run=str(run),status='pending')
            result['cases'].append(row)
            summary_path=run/'RESULTS.json'
            if not summary_path.exists():continue
            evidence=json.loads(summary_path.read_text())
            if evidence['status']!='complete_discovery_only':
                row['status']=evidence['status'];continue
            if not all(all(checks.values()) for checks in evidence['integrity'].values()):
                raise RuntimeError('Matched-comparison integrity failed')
            spec=json.loads((run/'spec.json').read_text())
            dirs={arm:Path(spec.get('reference_arms',{}).get(arm,run/arm)) for arm in ('stock','fsgr_disabled','saliency_rank')}
            scores={arm:json.loads((path/'final_validation/metrics_dreamsim.json').read_text()) for arm,path in dirs.items()}
            frozen=json.loads((dirs['stock']/'base_validation/metrics_dreamsim.json').read_text())
            candidate=scores['saliency_rank']
            comparisons={name:assess(reference,candidate) for name,reference in
                [('native',scores['stock']),('disabled',scores['fsgr_disabled']),('frozen',frozen)]}
            qualified=comparisons['native']['pass_gate'] and comparisons['disabled']['pass_gate'] and comparisons['frozen']['mean_improved']
            a={arm:data['aggregate'] for arm,data in scores.items()}
            change=100*(a['saliency_rank']['dreamsim']/a['stock']['dreamsim']-1)
            row.update(status='complete',metrics=a,comparisons=comparisons,qualified=qualified,
                relative_dreamsim_change_percent=change,validation_images=[v['image_stem'] for v in candidate['per_image']],
                metrics_sha256={arm:hashlib.sha256((directory/'final_validation/metrics_dreamsim.json').read_bytes()).hexdigest() for arm,directory in dirs.items()})
            if label=='t02 seed43':
                audit=json.loads((root/f'20261027_wriva_rank_t02_seed43_{protocol}_v1/FRESH_BASE_AUDIT.json').read_text())
                if not audit['fresh_initialization'] or not audit['seed_is_43']:
                    raise RuntimeError('New training seed was not verified')
                row['fresh_initial_training_seed_verified']=True
            lines.append(f"| {label} | {protocol} | {a['stock']['dreamsim']:.8f} | {a['fsgr_disabled']['dreamsim']:.8f} | {a['saliency_rank']['dreamsim']:.8f} | {change:+.3f}% | {'pass' if qualified else 'fail'} |")
    if all(row['status']=='complete' for row in result['cases']):
        result['status']='complete_locked_confirmation'
        result['all_dense_cases_qualified']=all(row['qualified'] for row in result['cases'] if row['protocol']=='reconstruction')
        result['all_heldout_cases_qualified']=all(row['qualified'] for row in result['cases'] if row['protocol']=='heldout')
        result['rank_configuration_replicated_across_both_protocols']=all(row['qualified'] for row in result['cases'])
    lines+=['','Status: '+result['status'],'',
        'A gate pass requires mean improvement over the frozen scene and the original per-view preservation gate against both native and disabled-guidance continuation. Small gains that fail confirmation remain negative replication results. Reporting-test views stay unused for choosing the next method.','',
        '```json',json.dumps(result,indent=2),'```','']
    (root/'WRIVA_RANK_CONFIRMATION.json').write_text(json.dumps(result,indent=2)+'\n')
    (root/'WRIVA_RANK_CONFIRMATION.md').write_text('\n'.join(lines))
    print(result['status'])
    return result


if __name__=='__main__':collect(Path(sys.argv[1]))
