#!/usr/bin/env python3
"""Build a portable, offline Paper 2 explainer from recorded validation artifacts."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SCRATCH = Path('/scratch/qzf7nj/wriva/fsgr_research')
VIEWS = ['image_000055', 'image_000061']


def build(output, scratch):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'assets').mkdir(exist_ok=True)
    (output / 'sources').mkdir(exist_ok=True)
    hashes, images, references = {}, {}, {}

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def read(path):
        hashes[str(path)] = digest(path)
        return json.loads(path.read_text())

    def asset(path):
        sha = digest(path)
        name = f'assets/{sha[:24]}.png'
        target = output / name
        if not target.exists():
            shutil.copyfile(path, target)
        assert digest(target) == sha
        images.setdefault(name, {'sha256': sha, 'sources': [], 'bytes': path.stat().st_size})
        if str(path) not in images[name]['sources']:
            images[name]['sources'].append(str(path))
        return name

    def result(folder, protocol, arm, seed, cohort, budget=100):
        metric = folder / 'validation/metrics_dreamsim.json'
        audit_path = folder / 'component_audit.json'
        if not metric.exists() or not audit_path.exists():
            failure = folder / 'RESOURCE_FAILURE.json'
            return {'protocol': protocol, 'arm': arm, 'seed': seed, 'cohort': cohort,
                    'budget': budget, 'status': 'resource_failure' if failure.exists() else 'pending',
                    'failure': read(failure) if failure.exists() else None}
        m, audit = read(metric), read(audit_path)
        assert audit['status'] == 'passed', (folder, audit['status'])
        assert m.get('reporting_test_scored') is False
        assert m['num_images'] == 5
        row = {'protocol': protocol, 'arm': arm, 'seed': seed, 'cohort': cohort,
               'budget': budget, 'status': 'complete', 'aggregate': m['aggregate'],
               'per_image': m['per_image'], 'images': {}, 'count': audit['final_gaussians'],
               'seconds': audit['seconds'], 'updates': audit['iterations'],
               'gpu': audit['gpu'], 'settings': audit['settings']}
        assert row['gpu'] == 'NVIDIA RTX A6000'
        for i in m['per_image']:
            stem = i['image_stem']
            old = references.setdefault(stem, i['ground_truth_sha256'])
            assert old == i['ground_truth_sha256'], ('Ground truth mismatch', stem)
            if stem in VIEWS:
                p = folder / 'validation/pairs'
                gt, pred = p / f'gt_{stem}.png', p / f'pred_{stem}.png'
                assert digest(gt) == i['ground_truth_sha256']
                assert digest(pred) == i['prediction_sha256']
                row['images'][stem] = {'gt': asset(gt), 'pred': asset(pred)}
        return row

    component_stage = scratch / '20261028_wriva_original_components_v2'
    arms = read(component_stage / 'PLAN.json')['arms']
    components = [result(component_stage / 'cases' / p / a, p, a, 42, 'original_components')
                  for p in ['reconstruction', 'heldout'] for a in arms]
    baseline_stage = scratch / '20261028_wriva_baseline_controls_v1'
    baselines = [r for r in components if r['arm'] in ['native', 'disabled']]
    baselines += [result(baseline_stage / 'cases' / f'{p}_seed{s}' / a, p, a, s, 'baseline_repeats')
                  for s in [43, 44] for p in ['reconstruction', 'heldout'] for a in ['native', 'disabled']]
    trace = read(baseline_stage / 'TRAINING_TRACE_COMPARISON.json')
    parity = read(baseline_stage / 'PARITY_PROBE.json')
    budgets, screens = [], []
    for name, p in [('20261028_wriva_validation_budget_pilot_v1', 'heldout'),
                    ('20261028_wriva_recreation_budget_pilot_v2', 'reconstruction')]:
        stage = scratch / name
        plan = read(stage / 'PLAN.json')
        for t in plan['tasks']:
            budget = int(t['case'][6:]) if t['case'].startswith('budget') else 100
            r = result(stage / 'cases' / t['case'] / t['arm'], p, t['arm'], 42,
                       'budget' if budget < 100 else 'screen', budget)
            if budget < 100:
                r['context_count'] = {50: 43, 25: 22}[budget]
                r['training_count'] = r['context_count'] + (15 if p == 'reconstruction' else 0)
                budgets.append(r)
            else:
                screens.append(r)
    for p in ['reconstruction', 'heldout']:
        r = next(r for r in components if r['protocol'] == p and r['arm'] == 'native').copy()
        r.update(context_count=85, training_count=100 if p == 'reconstruction' else 85)
        budgets.append(r)

    paired_stage = scratch / '20261028_paired_free_space_v1'
    paired_results = read(paired_stage / 'RESULTS.json')
    paired = []
    for case in paired_results['cases']:
        for arm, r in case['arms'].items():
            row = {'case': case['name'], 'protocol': case['protocol'], 'seed': case['training_seed'],
                   'arm': arm, 'status': r['status'], 'aggregate': r.get('aggregate'),
                   'count': r.get('final_count'), 'images': {}}
            if r['status'] == 'complete':
                # Include one diagnostic view per branch; not an estimate of typical quality.
                p = paired_stage / case['name'] / arm / 'validation/pairs'
                stem = 'image_000061'
                gt, pred = p / f'gt_{stem}.png', p / f'pred_{stem}.png'
                assert digest(gt) == references[stem]
                row['images'][stem] = {'gt': asset(gt), 'pred': asset(pred)}
            paired.append(row)

    query = subprocess.run(['sacct', '-j', '22102509,22102536,22102617,22102757',
                            '--format=JobID,State,ExitCode,Elapsed', '-X', '-P'],
                           text=True, capture_output=True, check=True)
    historical_tables = []
    current_title, table = '', []
    for line in (HERE.parent / 'results.md').read_text().splitlines() + ['']:
        if line.startswith('## '):
            current_title = line[3:]
        if line.startswith('|'):
            table.append([cell.strip() for cell in line.strip().strip('|').split('|')])
        elif table:
            historical_tables.append({'title': current_title, 'headers': table[0], 'rows': table[2:]})
            table = []
    data = {'built_utc': datetime.now(timezone.utc).isoformat(), 'baselines': baselines,
            'components': components, 'budgets': budgets, 'screens': screens,
            'paired': paired, 'arms': arms, 'views': VIEWS, 'historical_tables': historical_tables,
            'trace': [{k: r[k] for k in ['seed', 'protocol', 'initial_states_equal',
                                        'first_camera_index_divergence', 'first_loss_divergence',
                                        'first_count_divergence']} for r in trace['rows']],
            'job_status': query.stdout, 'reference_sha256': references,
            'reporting_test_used_for_selection': False,
            'scope': 'Five t02 validation-designated images. Recreation includes them; heldout excludes them.'}
    # Preserve the historical supplement separately; it is not pooled with the new cohort.
    shutil.copyfile(HERE.parent / 'results.md', output / 'sources/historical_results.md')
    shutil.copyfile(HERE.parent / 'working_draft.md', output / 'sources/working_draft.md')
    hashes[str(HERE.parent / 'results.md')] = digest(HERE.parent / 'results.md')
    hashes[str(HERE.parent / 'working_draft.md')] = digest(HERE.parent / 'working_draft.md')
    (output / 'sources/data.json').write_text(json.dumps(data, indent=2) + '\n')
    (output / 'sources/job_status.txt').write_text(query.stdout)
    all_rows = baselines + [r for r in components if r['arm'] not in ['native', 'disabled']] + budgets + screens + paired
    with (output / 'sources/results.csv').open('w', newline='') as f:
        fields = ['cohort', 'protocol', 'seed', 'arm', 'budget', 'status', 'updates', 'count',
                  'seconds', 'dreamsim', 'psnr', 'ssim', 'lpips']
        writer = csv.DictWriter(f, fields); writer.writeheader()
        seen = set()
        for r in all_rows:
            row = {k: r.get(k) for k in fields}
            row.update({k: (r.get('aggregate') or {}).get(k) for k in ['dreamsim', 'psnr', 'ssim', 'lpips']})
            if 'case' in r:
                row['cohort'] = 'shared_prefix_empty_space'
            identity = tuple(row[k] for k in ['cohort', 'protocol', 'seed', 'arm', 'budget'])
            if identity in seen:
                # The 100% native budget reference reuses its original component run.
                continue
            seen.add(identity)
            writer.writerow(row)
    js = (HERE / 'app.js').read_text()
    css = (HERE / 'style.css').read_text()
    page = (HERE / 'template.html').read_text().replace('/* INLINE_STYLE */', css)
    page = page.replace('/* INLINE_DATA */', json.dumps(data).replace('</', '<\\/'))
    page = page.replace('/* INLINE_SCRIPT */', js)
    (output / 'index.html').write_text(page)
    manifest = {'built_utc': data['built_utc'], 'source_sha256': hashes, 'images': images,
                'unique_image_count': len(images), 'image_bytes': sum(x['bytes'] for x in images.values()),
                'builder_sha256': {p.name: digest(p) for p in HERE.iterdir() if p.is_file()},
                'pixel_policy': 'Exact copied scored PNGs; browser resizing only. Schematics explicitly illustrative.',
                'reporting_test_scored_for_this_explainer': False}
    (output / 'sources/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'README.txt').write_text('Open index.html in a modern browser. Keep assets and sources beside it.\n'
        'Works offline; no server, external scripts, fonts, login, or network needed.\n'
        'Results are a dated snapshot, not live job status. Sources/results.csv and data.json retain numbers.\n')
    print(json.dumps({'output': str(output), 'unique_pngs': len(images),
                      'image_megabytes': round(manifest['image_bytes'] / 1e6, 1), 'built_utc': data['built_utc']}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--scratch', type=Path, default=DEFAULT_SCRATCH)
    args = ap.parse_args()
    build(args.output.resolve(), args.scratch)
