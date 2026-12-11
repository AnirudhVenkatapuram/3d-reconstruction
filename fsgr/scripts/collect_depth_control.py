"""Collect validation-only depth controls, retaining the stronger native reference."""
from pathlib import Path
import json
import sys
from collect_evidence_revision import assess


def collect(run):
    spec=json.loads((run/'spec.json').read_text());result=dict(status='incomplete',arms={},comparisons={},positive_method_claim=False,
        confidence_policy=spec.get('confidence_policy','quantile'),reference_native_run=spec.get('reference_native_run'))
    lines=['# Expected-depth prior control','',
        'Fresh 30,000-update training with fixed WRIVA poses and identical random initialization. Validation only. Not a full DNGaussian or VGGS reproduction.','',
        '| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians |','|---|---:|---:|---:|---:|---:|']
    scores={}
    for arm in spec['arms']:
        path=run/arm/'validation/metrics_dreamsim.json'
        audit=run/arm/'control_audit.json'
        if not path.exists() or not audit.exists():
            result['arms'][arm]=dict(status='missing_or_failed');continue
        data=json.loads(path.read_text());control=json.loads(audit.read_text())
        if (control['reporting_test_scored'] or not control['initial_parameters_identical_to_native'] or
            control['iterations']!=30000):raise RuntimeError('Full-training control audit failed')
        if arm!='stock_depth_output' and not control['depth_statistics']['full_strength_seen']:
            raise RuntimeError('Depth prior was not exercised')
        scores[arm]=data;a=data['aggregate']
        result['arms'][arm]=dict(status='complete',aggregate=a,audit=control)
        lines.append(f"| {arm} | {a['dreamsim']:.8f} | {a['psnr']:.4f} | {a['ssim']:.6f} | {a['lpips']:.6f} | {control['final_count']} |")
    if len(scores)==len(spec['arms']):
        original=json.loads(Path(spec['reference_validation']).read_text())
        continued=json.loads(Path(spec['strong_native_validation']).read_text())
        for arm in (name for name in spec['arms'] if name!='stock_depth_output'):
            candidate=scores[arm]
            gates=dict(vs_native_depth_output=assess(scores['stock_depth_output'],candidate),
                vs_original_native=assess(original,candidate),vs_continued_native=assess(continued,candidate))
            gates['qualified_for_confirmation']=all(gates[name]['pass_gate'] for name in
                ('vs_native_depth_output','vs_original_native','vs_continued_native'))
            if arm!='depth_001' and 'depth_001' in scores:
                gates['vs_coupled_depth_001']=assess(scores['depth_001'],candidate)
                if arm.startswith(('separate_','shape_')):
                    gates['qualified_for_confirmation'] &= gates['vs_coupled_depth_001']['pass_gate']
            if arm.startswith('shape_') and 'separate_all_001' in scores:
                gates['vs_separate_all_001']=assess(scores['separate_all_001'],candidate)
                gates['qualified_for_confirmation'] &= gates['vs_separate_all_001']['pass_gate']
            result['comparisons'][arm]=gates
        result['status']='complete_validation_discovery'
    lines+=['','Status: '+result['status'],'',
        'Qualification requires the original mean/per-view gate against the native expected-depth-channel control, original 30k native scene and stronger 33k native continuation. A pass is a discovery requiring fixed-setting confirmation, not a novelty or publication claim.','',
        '```json',json.dumps(result,indent=2),'```','']
    (run/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');(run/'RESULTS.md').write_text('\n'.join(lines))
    print(result['status'])
    return result


if __name__=='__main__':collect(Path(sys.argv[1]))
