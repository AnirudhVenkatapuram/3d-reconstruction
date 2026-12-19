"""Report every frozen geometric-prior replication, including mean and view failures."""
from pathlib import Path
import hashlib
import json
import sys

from collect_evidence_revision import assess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    decision=root/'DEPTH_CONFIRMATION_DECISION.json'
    choice=json.loads(decision.read_text())
    result=dict(status='incomplete',cases=[],positive_method_claim=False,
        discovery_per_view_gate_passed=False,decision_sha256=sha(decision),
        scope='Validation only. Two captures of the same campus; true initial seeds42/43 for t02 and seed42 for t04. Diagnostic replication despite failed discovery per-view gates.')
    lines=['# Locked geometric-prior diagnostic replication','',result['scope'],'',
        '| Capture | Initial seed | Protocol | Original native30k | Stronger native33k | Native depth output30k | Depth prior30k | Change vs stronger native | All per-view gates |',
        '|---|---:|---|---:|---:|---:|---:|---:|---|']
    for capture,seed in [('t02',42),('t04',42),('t02',43)]:
        for protocol in ('reconstruction','heldout'):
            discovery=(capture,seed)==('t02',42)
            name=f'20261027_wriva_depth_{protocol}_v1' if discovery else f'20261027_wriva_depth_{capture}_seed{seed}_{protocol}_confirmation_v1'
            run=root/name;spec=json.loads((run/'spec.json').read_text())
            row=dict(capture=capture,training_seed=seed,protocol=protocol,phase='discovery' if discovery else 'locked_diagnostic_replication',run=str(run),status='pending')
            result['cases'].append(row)
            if spec.get('confidence_policy','quantile')!=choice['confidence_policy']:
                raise RuntimeError('Frozen mask policy changed')
            if not discovery:
                if sha(run/'FROZEN_DISCOVERY_DECISION.json')!=sha(decision):
                    raise RuntimeError('Confirmation decision changed')
                if spec['arms']!=['stock_depth_output',*choice['depth_arms']]:
                    raise RuntimeError('Confirmation candidate changed')
            paths=dict(original_native=Path(spec['reference_validation']),stronger_native=Path(spec['strong_native_validation']),
                native_depth_output=run/'stock_depth_output/validation/metrics_dreamsim.json',
                candidate=run/'depth_001/validation/metrics_dreamsim.json')
            if not all(path.exists() for path in paths.values()):continue
            if not all((run/arm/'control_audit.json').exists() for arm in ['stock_depth_output','depth_001']):continue
            scores={name:json.loads(path.read_text()) for name,path in paths.items()}
            candidate=scores['candidate']
            checksums={item['image_stem']:item['ground_truth_sha256'] for item in candidate['per_image']}
            for data in scores.values():
                if {item['image_stem']:item['ground_truth_sha256'] for item in data['per_image']}!=checksums:
                    raise RuntimeError('Ground-truth view identities or pixels changed')
            for arm in ['stock_depth_output','depth_001']:
                audit=json.loads((run/arm/'control_audit.json').read_text())
                init=json.loads((run/arm/'initialization.json').read_text())
                if not audit['initial_parameters_identical_to_native'] or audit['reporting_test_scored'] or init['seed']!=seed:
                    raise RuntimeError('Matched initial training seed or evaluation scope failed')
            comparisons={name:assess(data,candidate) for name,data in scores.items() if name!='candidate'}
            aggregates={name:data['aggregate'] for name,data in scores.items()}
            change=100*(aggregates['candidate']['dreamsim']/aggregates['stronger_native']['dreamsim']-1)
            row.update(status='complete',metrics=aggregates,comparisons=comparisons,
                mean_improves_all_references=all(gate['mean_improved'] for gate in comparisons.values()),
                all_per_view_gates_passed=all(gate['pass_gate'] for gate in comparisons.values()),
                relative_change_vs_stronger_native_percent=change,
                metrics_sha256={name:sha(path) for name,path in paths.items()},validation_view_sha256=checksums)
            values=[aggregates[name]['dreamsim'] for name in ['original_native','stronger_native','native_depth_output','candidate']]
            lines.append(f'| {capture} | {seed} | {protocol} | '+ ' | '.join(f'{value:.8f}' for value in values)+f" | {change:+.2f}% | {'pass' if row['all_per_view_gates_passed'] else 'fail'} |")
    if all(row['status']=='complete' for row in result['cases']):
        result['status']='complete_locked_diagnostic_replication'
        result['mean_improves_all_references_in_all_cases']=all(row['mean_improves_all_references'] for row in result['cases'])
        result['all_per_view_gates_passed']=all(row['all_per_view_gates_passed'] for row in result['cases'])
    lines+=['','Status: '+result['status'],'',
        'Depth weight0.001 and quantile confidence mask were frozen after the complete t02seed42 sweep. No reporting-test result selected this setting. Reconstruction validation overlaps training by design; held-out validation is excluded from both student and teacher.',
        '', 'Mean improvements and per-view preservation are separate findings. A mean improvement does not erase a failed per-view gate. Fixed seeds do not imply deterministic rasterizer trajectories. Gaussian counts vary under native density control, so this is not a fixed-capacity or efficiency claim.',
        '', '```json',json.dumps(result,indent=2),'```','']
    (root/'WRIVA_DEPTH_CONFIRMATION.json').write_text(json.dumps(result,indent=2)+'\n')
    (root/'WRIVA_DEPTH_CONFIRMATION.md').write_text('\n'.join(lines))
    print(result['status'])
    return result


if __name__=='__main__':collect(Path(sys.argv[1]))
