"""Keep initialization effects separate from FSGR loss/steering claims."""
from pathlib import Path
import json,sys
from collect_evidence_revision import assess


def collect(run):
    spec=json.loads((run/'spec.json').read_text());scores={};arms={}
    result=dict(status='incomplete',arms=arms,comparisons={},positive_fsgr_claim=False,
        scope='Native Gaussian initialization controls; no feature or geometry loss. Validation only; no reporting-test selection.')
    lines=['# Training-prior Gaussian initialization controls','',result['scope'],'',
        '| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians |', '|---|---:|---:|---:|---:|---:|']
    for arm in spec['arms']:
        path=run/arm/'validation/metrics_dreamsim.json';audit=run/arm/'initialization_audit.json'
        if not path.exists() or not audit.exists():arms[arm]=dict(status='pending_or_failed');continue
        control=json.loads(audit.read_text());score=json.loads(path.read_text())
        if control['iterations']!=30000 or control['initialization']['initial_count']!=50000 or control['reporting_test_scored']:
            raise RuntimeError('Initialization comparison scope failed')
        if control['geometry_loss'] or control['feature_loss'] or control['output_depth_during_training']:
            raise RuntimeError('Initialization-only control was confounded with guidance/render changes')
        scores[arm]=score;arms[arm]=dict(status='complete',aggregate=score['aggregate'],audit=control)
        a=score['aggregate'];lines.append(f"| {arm} | {a['dreamsim']:.8f} | {a['psnr']:.4f} | {a['ssim']:.6f} | {a['lpips']:.6f} | {control['final_count']} |")
    if len(scores)==len(spec['arms']):
        references=dict(fresh_native_rgb=scores['native_rgb'],native_depth_output=json.loads(Path(spec['reference_depth_output']).read_text()),
                        stronger_native_33k=json.loads(Path(spec['strong_native_validation']).read_text()))
        for arm in ['prior_geometry','prior_geometry_rgb']:
            candidate=scores[arm];checksum={row['image_stem']:row['ground_truth_sha256'] for row in candidate['per_image']}
            for reference in references.values():
                if {row['image_stem']:row['ground_truth_sha256'] for row in reference['per_image']}!=checksum:
                    raise RuntimeError('Ground truth differs across initialization references')
            gates={name:assess(reference,candidate) for name,reference in references.items()}
            gates['qualified_for_confirmation']=all(gates[name]['pass_gate'] for name in references)
            if arm=='prior_geometry_rgb':gates['vs_geometry_without_color']=assess(scores['prior_geometry'],candidate)
            result['comparisons'][arm]=gates
        result['status']='complete_validation_discovery'
    lines+=['','Status: '+result['status'],'',
        'Geometric and color initialization are conventional controls, not a new FSGR architecture or a quality claim without fixed-setting replication. Counts and updates are matched initially; native density control can change final counts.','',
        '```json',json.dumps(result,indent=2),'```','']
    (run/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');(run/'RESULTS.md').write_text('\n'.join(lines));print(result['status'])
    return result


if __name__=='__main__':collect(Path(sys.argv[1]))
