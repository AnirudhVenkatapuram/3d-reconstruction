"""Evaluate the Gaussian empty-space prior against matched and stronger controls."""
from pathlib import Path
import json,sys
from collect_evidence_revision import assess


def collect(run):
    spec=json.loads((run/'spec.json').read_text());scores={}
    result=dict(status='incomplete',arms={},comparisons={},positive_method_claim=False,
        scope='Fresh native-RGB training with a matched disabled density/sampling graph. Canonical validation only; supplied WRIVA poses fixed.')
    lines=['# Observed-ray empty-space control','',result['scope'],'',
        '| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians | Maximum raw density |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm in spec['arms']:
        path=run/arm/'validation/metrics_dreamsim.json';audit=run/arm/'control_audit.json'
        if not path.exists() or not audit.exists():result['arms'][arm]=dict(status='pending_or_failed');continue
        data=json.loads(path.read_text());control=json.loads(audit.read_text())
        if control['iterations']!=30000 or not control['initial_parameters_identical_to_native'] or control['reporting_test_scored'] or control['output_depth_during_training']:
            raise RuntimeError('Free-space run differs from the declared native RGB training scope')
        if not control['statistics']['sampler_rng_unchanged'] or not control['statistics']['full_strength_seen']:
            raise RuntimeError('Free-space sampling/guidance audit failed')
        scores[arm]=data;a=data['aggregate'];result['arms'][arm]=dict(status='complete',aggregate=a,audit=control)
        lines.append(f"| {arm} | {a['dreamsim']:.8f} | {a['psnr']:.4f} | {a['ssim']:.6f} | {a['lpips']:.6f} | {control['final_count']} | {control['statistics']['maximum_raw_density']:.6g} |")
    if len(scores)==len(spec['arms']):
        references=dict(disabled=scores['disabled'],fresh_native_rgb=json.loads(Path(spec['reference_native_rgb']).read_text()),
            native_depth_output=json.loads(Path(spec['reference_native_depth_output']).read_text()),
            stronger_native_33k=json.loads(Path(spec['strong_native_validation']).read_text()))
        for arm in ['free_0001','free_001']:
            checksum={v['image_stem']:v['ground_truth_sha256'] for v in scores[arm]['per_image']}
            for reference in references.values():
                if {v['image_stem']:v['ground_truth_sha256'] for v in reference['per_image']}!=checksum:
                    raise RuntimeError('Native and free-space controls use different target pixels')
            gates={name:assess(data,scores[arm]) for name,data in references.items()}
            gates['qualified_for_confirmation']=all(gates[name]['pass_gate'] for name in references)
            result['comparisons'][arm]=gates
        result['status']='complete_validation_discovery'
    lines+=['','Status: '+result['status'],'',
        'Free-space density is a volumetric surrogate motivated by near-camera occlusion regularization. It is not a FreeNeRF reproduction or a new architecture claim. Relative depth, sampled free space and supplied cameras can all be imperfect. Keep all failures, primitive counts and per-view gates; fixed initialization does not imply deterministic CUDA training.','',
        '```json',json.dumps(result,indent=2),'```','']
    (run/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');(run/'RESULTS.md').write_text('\n'.join(lines));print(result['status']);return result


if __name__=='__main__':collect(Path(sys.argv[1]))
