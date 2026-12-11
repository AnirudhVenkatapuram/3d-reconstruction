"""Summarize frozen validation cleanup, retaining failed gates and provenance."""
import argparse
import hashlib
import json
from pathlib import Path

from collect_evidence_revision import assess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_hashes(data, key):
    return {row['image_stem']: row[key] for row in data['per_image']}


def metric_identity(data):
    source = data['dreamsim_source']
    return {key: source[key] for key in ('dreamsim_version', 'dreamsim_type', 'parameter_sha256')}


def collect(run):
    spec = json.loads((run / 'spec.json').read_text())
    result = dict(status='complete_frozen_validation_diagnostic', cases={},
                  positive_method_claim=False, reporting_test_scored=False,
                  inputs_sha256={'spec.json': sha(run / 'spec.json')})
    lines = ['# Frozen camera-clearance diagnostic', '',
             'Training-derived camera exclusion volumes are heuristic. All variants mask opacity without SGD; '
             'the original parameters are restored. This screen is not a compression or geometry-accuracy result.', '',
             '| Field | Variant | DreamSim | PSNR | SSIM | LPIPS | Suppressed | Per-view gate |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    for case in spec['cases']:
        directory = run / case['name']
        reference_path = Path(case['reference_validation'])
        reference = json.loads(reference_path.read_text())
        audit_path = directory / 'FROZEN_AUDIT.json'
        audit = json.loads(audit_path.read_text())
        if not audit['parameters_unchanged'] or audit['optimizer_updates'] != 0 or audit['reporting_test_scored']:
            raise RuntimeError('Frozen-field integrity failed')
        result['inputs_sha256'][str(reference_path)] = sha(reference_path)
        result['inputs_sha256'][str(audit_path.relative_to(run))] = sha(audit_path)
        variants = {}
        for label in spec.get('variants', ('frozen', 'empty10', 'empty25', 'guard10', 'guard25')):
            path = directory / label / 'metrics_dreamsim.json'
            data = json.loads(path.read_text())
            if data['optimizer_updates'] != 0 or data['reporting_test_scored']:
                raise RuntimeError('Cleanup scope changed')
            if image_hashes(reference, 'ground_truth_sha256') != image_hashes(data, 'ground_truth_sha256'):
                raise RuntimeError('Validation target pixels differ')
            if metric_identity(reference) != metric_identity(data):
                raise RuntimeError('DreamSim model identity differs')
            if label == 'frozen':
                if image_hashes(reference, 'prediction_sha256') != image_hashes(data, 'prediction_sha256'):
                    raise RuntimeError('Unmodified checkpoint prediction pixels differ')
                for row in data['per_image']:
                    old = next(r for r in reference['per_image'] if r['image_stem'] == row['image_stem'])
                    if abs(old['dreamsim'] - row['dreamsim']) > 1e-7:
                        raise RuntimeError('Unmodified checkpoint DreamSim differs')
            for row in data['per_image']:
                for prefix, key in [('gt', 'ground_truth_sha256'), ('pred', 'prediction_sha256')]:
                    if sha(path.parent / 'pairs' / f"{prefix}_{row['image_stem']}.png") != row[key]:
                        raise RuntimeError('Saved prediction/reference pixels changed')
            gate = None if label == 'frozen' else assess(reference, data)
            variants[label] = dict(aggregate=data['aggregate'], suppressed_gaussians=data['suppressed_gaussians'],
                                   total_gaussians=data['total_gaussians'], gate=gate)
            result['inputs_sha256'][str(path.relative_to(run))] = sha(path)
            a = data['aggregate']
            lines.append(f"| {case['name']} | {label} | {a['dreamsim']:.8f} | {a['psnr']:.4f} | "
                         f"{a['ssim']:.6f} | {a['lpips']:.6f} | {data['suppressed_gaussians']} | "
                         f"{'reference' if gate is None else 'pass' if gate['pass_gate'] else 'fail'} |")
        result['cases'][case['name']] = dict(variants=variants, frozen_integrity=audit,
                                            baseline_prediction_pixels_identical=True, metric_model_identical=True)
    labels = set.intersection(*(set(case['variants']) for case in result['cases'].values())) - {'frozen'}
    result['all_field_gate_passes'] = sorted(label for label in labels if all(
        case['variants'][label]['gate']['pass_gate'] for case in result['cases'].values()))
    lines += ['', 'Settings passing the original per-view gate for every recorded field: '
              + (', '.join(result['all_field_gate_passes']) or 'none') + '. '
              'Thresholds were not selected separately for each validation image. '
              'These are validation diagnostics; a gate pass does not establish broad generalization.', '']
    (run / 'RESULTS.json').write_text(json.dumps(result, indent=2) + '\n')
    (run / 'RESULTS.md').write_text('\n'.join(lines))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    collect(parser.parse_args().run.resolve())
