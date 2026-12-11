"""Collect every preregistered paired fork, retaining missing and failed cases."""
import argparse
import hashlib
import json
from pathlib import Path

from collect_evidence_revision import assess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_fork(prefix, audit, first, metric, environment, reference=None):
    if (audit['initial_step'], audit['final_step']) != (1001, 29999):
        raise RuntimeError('Incomplete native iteration range')
    if audit['reporting_test_scored'] or not audit['training_only_teacher'] or not audit['initial_parameters_identical_to_native']:
        raise RuntimeError('Teacher, initialization or reporting scope differs')
    if environment['gpu'] != prefix['gpu'] or environment['gpu'] != 'NVIDIA RTX A6000':
        raise RuntimeError('Fork hardware differs')
    if audit['restored_component_digests'] != prefix['component_digests']:
        raise RuntimeError('Shared training state differs')
    if not first['first_forward_matches_prefix'] or first['first_forward'] != prefix['first_forward']:
        raise RuntimeError('Initial RGB/camera/prior sample parity failed')
    if first['checkpoint_sha256'] != prefix['checkpoint_sha256']:
        raise RuntimeError('Shared checkpoint differs')
    if not audit['stats']['sampler_rng_unchanged'] or not audit['stats']['full_strength_seen']:
        raise RuntimeError('Sampling or guidance schedule failed')
    if reference is not None:
        identity = lambda d: {key: d['dreamsim_source'][key] for key in
                              ['dreamsim_type', 'dreamsim_version', 'parameter_sha256']}
        if identity(metric) != identity(reference):
            raise RuntimeError('DreamSim parameters differ')
        targets = lambda d: {row['image_stem']: row['ground_truth_sha256'] for row in d['per_image']}
        if targets(metric) != targets(reference):
            raise RuntimeError('Validation target pixels differ')


def collect(run):
    tasks = json.loads((run / 'tasks.json').read_text())
    declaration = json.loads((run / 'DECLARATION.json').read_text())
    arms = list(declaration['arms'])
    result = dict(status='incomplete', cases=[], inputs_sha256={}, reporting_test_scored=False,
                  positive_method_claim=False, declaration_sha256=sha(run / 'DECLARATION.json'))
    lines = ['# Shared-state empty-space validation study', '',
             'All four arms branch after native step1000 with identical audited model, optimizer, scheduler, '
             'density-control, camera and RNG state. All hardware is A6000. Two zero-weight forks measure residual '
             'trajectory sensitivity; they are not a confidence interval. No reporting-test scores select settings.', '',
             '| Case | Arm | DreamSim | PSNR | SSIM | LPIPS | Gaussians | Gates vs both zero-weight forks |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    for task in tasks:
        directory = Path(task)
        spec = json.loads((directory / 'spec.json').read_text())
        case = dict(name=directory.name, capture=spec['capture'], training_seed=spec['training_seed'],
                    protocol=spec['protocol'], status='incomplete', arms={}, comparisons={})
        prefix_path = directory / 'prefix/paired_prefix.json'
        prefix = json.loads(prefix_path.read_text()) if prefix_path.exists() else None
        scores, binaries = {}, set()
        for arm in arms:
            field = directory / arm
            paths = dict(audit=field / 'paired_audit.json', first=field / 'first_forward_verified.json',
                         metric=field / 'validation/metrics_dreamsim.json', environment=field / 'environment.json')
            missing = [str(path.relative_to(directory)) for path in paths.values() if not path.exists()]
            if missing or prefix is None:
                case['arms'][arm] = dict(status='pending_or_failed', missing=missing)
                lines.append(f"| {directory.name} | {arm} | pending/failed | | | | | pending |")
                continue
            data = {key: json.loads(path.read_text()) for key, path in paths.items()}
            verify_fork(prefix, **data, reference=next(iter(scores.values()), None))
            metric = data['metric']
            for row in metric['per_image']:
                for image_prefix, key in [('gt', 'ground_truth_sha256'), ('pred', 'prediction_sha256')]:
                    if sha(field / 'validation/pairs' / f"{image_prefix}_{row['image_stem']}.png") != row[key]:
                        raise RuntimeError('Scored image pixels changed')
            binaries.add(data['audit']['gsplat_binary_sha256'])
            if data['audit']['phase'] != arm:
                raise RuntimeError('Arm identity differs')
            for path in paths.values():
                result['inputs_sha256'][str(path)] = sha(path)
            scores[arm] = metric
            case['arms'][arm] = dict(status='complete', aggregate=metric['aggregate'],
                                    final_count=data['audit']['final_count'],
                                    gsplat_binary_sha256=data['audit']['gsplat_binary_sha256'])
        if len(binaries) > 1:
            raise RuntimeError('Within-case CUDA binaries differ')
        if prefix is not None:
            result['inputs_sha256'][str(prefix_path)] = sha(prefix_path)
        if len(scores) == len(arms):
            case['status'] = 'complete'
            case['disabled_repeat_difference'] = scores['disabled_repeat']['aggregate']['dreamsim'] - scores['disabled']['aggregate']['dreamsim']
            case['disabled_repeat_per_view_gate'] = assess(scores['disabled'], scores['disabled_repeat'])
            for arm in ['free_0001', 'free_001']:
                gates = {ref: assess(scores[ref], scores[arm]) for ref in ['disabled', 'disabled_repeat']}
                case['comparisons'][arm] = dict(gates=gates, both_paired_gates_passed=all(g['pass_gate'] for g in gates.values()))
        for arm, row in case['arms'].items():
            if row['status'] != 'complete':
                continue
            a = row['aggregate']
            gate = case['comparisons'].get(arm)
            label = 'reference' if arm.startswith('disabled') else 'pending' if gate is None else 'pass' if gate['both_paired_gates_passed'] else 'fail'
            lines.append(f"| {directory.name} | {arm} | {a['dreamsim']:.8f} | {a['psnr']:.4f} | {a['ssim']:.6f} | {a['lpips']:.6f} | {row['final_count']} | {label} |")
        result['cases'].append(case)
    if all(case['status'] == 'complete' for case in result['cases']):
        result['status'] = 'complete_paired_validation'
        result['settings_passing_all_paired_cases'] = [arm for arm in ['free_0001', 'free_001'] if all(
            case['comparisons'][arm]['both_paired_gates_passed'] for case in result['cases'])]
    lines += ['', 'Status: ' + result['status'], '',
              'Keep absolute quality, per-view regressions, both zero-weight controls, and all seeds/protocols. '
              'Two initial seeds of one capture do not establish a population effect or independent-site generalization. '
              'Any proposed method requires capture confirmation and locked reporting evaluation.', '']
    (run / 'RESULTS.json').write_text(json.dumps(result, indent=2) + '\n')
    (run / 'RESULTS.md').write_text('\n'.join(lines))
    print(result['status'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    collect(parser.parse_args().run.resolve())
