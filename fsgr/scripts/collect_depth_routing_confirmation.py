"""Replicate a routing contrast without selecting protocol-specific winners."""
from pathlib import Path
import hashlib,json,sys
from collect_evidence_revision import assess


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    decision=root/'DEPTH_ROUTING_REPLICATION_DECISION.json'
    result=dict(status='incomplete',decision_sha256=sha(decision),cases=[],positive_method_claim=False,
        scope='Fixed quantile targets and depth weight0.001. Validation only. Diagnostic gradient-routing contrast, not a promoted universal method. Two captures of one campus.')
    lines=['# Locked depth-gradient routing contrast','',result['scope'],'',
        '| Capture | Initial seed | Protocol | Native depth output | Coupled depth | Separate all | Shape frozen | Shape vs separate all | Original per-view gate |',
        '|---|---:|---|---:|---:|---:|---:|---:|---|']
    arms=['stock_depth_output','depth_001','separate_all_001','shape_frozen_001']
    for capture,seed in [('t02',42),('t04',42),('t02',43)]:
        for protocol in ['reconstruction','heldout']:
            discovery=(capture,seed)==('t02',42)
            name=f'20261027_wriva_depth_{protocol}_routing_v1' if discovery else f'20261027_wriva_depth_{capture}_seed{seed}_{protocol}_routing_confirmation_v1'
            run=root/name;spec=json.loads((run/'spec.json').read_text())
            row=dict(capture=capture,training_seed=seed,protocol=protocol,phase='discovery' if discovery else 'fixed_contrast_replication',run=str(run),status='pending')
            result['cases'].append(row)
            if not discovery and sha(run/'FROZEN_DISCOVERY_DECISION.json')!=sha(decision):
                raise RuntimeError('Routing contrast changed after discovery')
            paths={arm:run/arm/'validation/metrics_dreamsim.json' for arm in arms}
            if not all(path.exists() and (run/arm/'control_audit.json').exists() for arm,path in paths.items()):continue
            scores={arm:json.loads(path.read_text()) for arm,path in paths.items()}
            checksum={v['image_stem']:v['ground_truth_sha256'] for v in scores['depth_001']['per_image']}
            for arm,data in scores.items():
                if {v['image_stem']:v['ground_truth_sha256'] for v in data['per_image']}!=checksum:
                    raise RuntimeError('Routing methods differ in ground-truth images')
                audit=json.loads((run/arm/'control_audit.json').read_text())
                initialization=json.loads((run/arm/'initialization.json').read_text())
                if not audit['initial_parameters_identical_to_native'] or audit['reporting_test_scored'] or audit['iterations']!=30000 or initialization['seed']!=seed:
                    raise RuntimeError('Routing comparison seed/initialization/scope audit failed')
            references={arm:scores[arm] for arm in ['stock_depth_output','depth_001']}
            references['original_native']=json.loads(Path(spec['reference_validation']).read_text())
            references['stronger_native']=json.loads(Path(spec['strong_native_validation']).read_text())
            comparisons={arm:{name:assess(data,scores[arm]) for name,data in references.items()}
                for arm in ['separate_all_001','shape_frozen_001']}
            contrast=assess(scores['separate_all_001'],scores['shape_frozen_001'])
            means={arm:data['aggregate']['dreamsim'] for arm,data in scores.items()}
            change=100*(means['shape_frozen_001']/means['separate_all_001']-1)
            separate={v['image_stem']:v['dreamsim'] for v in scores['separate_all_001']['per_image']}
            changes={v['image_stem']:v['dreamsim']-separate[v['image_stem']] for v in scores['shape_frozen_001']['per_image']}
            largest=max(changes,key=changes.get);total=sum(changes.values())
            concentration=dict(largest_worsening_view=largest,largest_signed_increase=changes[largest],
                fraction_of_signed_total_increase=changes[largest]/total if total>0 else None)
            qualified=all(gate['pass_gate'] for gate in comparisons['shape_frozen_001'].values()) and contrast['pass_gate']
            row.update(status='complete',metrics={arm:data['aggregate'] for arm,data in scores.items()},
                comparisons=comparisons,shape_vs_separate_all=contrast,shape_vs_separate_all_percent=change,
                direction_matches_discovery=(change<0 if protocol=='reconstruction' else change>0),
                shape_passes_all_per_view_gates=qualified,per_view_signed_change_shape_minus_separate=changes,
                penalty_concentration=concentration,metrics_sha256={arm:sha(path) for arm,path in paths.items()})
            lines.append(f'| {capture} | {seed} | {protocol} | '+' | '.join(f'{means[arm]:.8f}' for arm in arms)+
                f" | {change:+.2f}% | {'pass' if qualified else 'fail'} |")
    if all(row['status']=='complete' for row in result['cases']):
        result['status']='complete_fixed_contrast_replication'
        result['direction_matches_discovery_in_all_cases']=all(row['direction_matches_discovery'] for row in result['cases'])
    lines+=['','Status: '+result['status'],'',
        'The discovery held-out penalty is dominated by one close-person view. A repeat of the mean direction alone does not establish a broad generalization boundary. Every view and original preservation gate remains in the record. Reporting tests do not select these settings.','',
        '```json',json.dumps(result,indent=2),'```','']
    (root/'WRIVA_DEPTH_ROUTING_CONFIRMATION.json').write_text(json.dumps(result,indent=2)+'\n')
    (root/'WRIVA_DEPTH_ROUTING_CONFIRMATION.md').write_text('\n'.join(lines));print(result['status'])
    return result


if __name__=='__main__':collect(Path(sys.argv[1]))
