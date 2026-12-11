#!/usr/bin/env python3
"""Build a portable working manuscript; final release requires completed evidence.

Uses only audited pilot values and, when present, the canonical v2 summary CSV.
Never launches experiments, fills missing results, or uploads anything.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import shutil
import statistics
import subprocess
import tarfile
import traceback
from collections import defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication')
CURRENT_COHORT = Path('/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1')
DIMENSIONS = dict(scene=['t02', 't04'], budget=[100, 90, 75],
                  track=['reconstruction', 'heldout'], pose_source=['wriva', 'colmap', 'vggt'],
                  renderer=['nerfacto', 'splatfacto'], seed=[42, 43, 44])
FIELDS = list(DIMENSIONS)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tex(value):
    mapping = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
               '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(mapping.get(c, c) for c in str(value))


def table(caption, headings, rows, label='', long=False):
    spec = ('p{5cm}' if long else 'l') + 'r' * (len(headings) - 1)
    header = ' & '.join(headings) + r' \\' + '\n\\midrule\n'
    values = '\n'.join(' & '.join(str(v) for v in row) + r' \\' for row in rows)
    body = header + values
    if long:
        return ('{\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{longtable}{' + spec + '}\n\\caption{' + caption +
                '}\\label{' + label + '}\\\\\n\\toprule\n' + header +
                '\\endfirsthead\n\\toprule\n' + header + '\\endhead\n' + values +
                '\n\\bottomrule\n\\end{longtable}\n}\n')
    return ('\\begin{table}[tb]\n\\centering\\small\n\\caption{' + caption + '}\n' +
            ('\\label{' + label + '}\n' if label else '') + '\\begin{tabular}{' + spec +
            '}\n\\toprule\n' + body + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')


def normalize(row):
    row = dict(row)
    for field in FIELDS:
        if field not in row:
            raise ValueError(f'Canonical row missing {field}')
    for field in ['budget', 'seed', 'n_scored', 'n_designated']:
        row[field] = int(row[field])
    aliases = {'holdout': 'heldout', 'recreation': 'reconstruction', 'nerf': 'nerfacto', '3dgs': 'splatfacto'}
    for field in ['scene', 'track', 'pose_source', 'renderer']:
        value = row[field].strip().lower()
        row[field] = aliases.get(value, value)
    for metric in ['psnr', 'ssim', 'lpips', 'dreamsim']:
        value = row.get(metric, '').strip()
        row[metric] = float(value) if value else None
    return row


def readiness(summary, metadata_path, human_path, manifest_path):
    blockers, rows, keys, raw_checks, hardware = [], [], [], [], []
    expected = set(itertools.product(*(DIMENSIONS[f] for f in FIELDS)))
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest_cells = {tuple(cell[f] for f in FIELDS): cell for cell in manifest.get('cells', [])}
    if summary.exists():
        with summary.open() as stream:
            for index, original in enumerate(csv.DictReader(stream), start=2):
                try:
                    row = normalize(original)
                    key = tuple(row[f] for f in FIELDS)
                    keys.append(key)
                    status = row.get('status', '').strip()
                    if status == 'complete' and not row['n_scored']:
                        blockers.append(f'Complete cell has no scored targets at CSV line {index}')
                    if key not in expected:
                        blockers.append(f'Unexpected canonical combination at CSV line {index}: {key}')
                    if not 0 <= row['n_scored'] <= row['n_designated'] or row['n_designated'] != (10 if row['scene'] == 't02' else 30):
                        blockers.append(f'Invalid scored/designated denominator at CSV line {index}')
                    if row['n_scored'] and any(row[k] is None or not math.isfinite(row[k]) for k in ['psnr', 'ssim', 'lpips', 'dreamsim']):
                        blockers.append(f'Missing/nonfinite metrics for scored CSV line {index}')
                    if status == 'calibration_failed' and not row.get('failure_reason'):
                        blockers.append(f'Unscored cell lacks explicit failure reason at CSV line {index}')
                    if status == 'calibration_failed':
                        failure = Path(row.get('output', '')) / 'cell_failed.json'
                        if not failure.exists():
                            blockers.append(f'Calibration outcome lacks accessible failure artifact at CSV line {index}')
                        else:
                            record = json.loads(failure.read_text())
                            raw_checks.append(dict(path=str(failure), sha256=sha(failure), type='calibration_failure'))
                            if record.get('status') != 'calibration_failed':
                                blockers.append(f'Failure artifact status differs at CSV line {index}')
                    metric = row.get('metric_path') or row.get('source') or row.get('metrics_path')
                    digest = row.get('metric_sha256') or row.get('source_sha256')
                    if metric and digest and Path(metric).exists():
                        actual = sha(metric)
                        raw_checks.append(dict(path=metric, sha256=actual, matches=actual == digest))
                        if actual != digest:
                            blockers.append(f'Raw metric hash mismatch at CSV line {index}')
                        payload = json.loads(Path(metric).read_text())
                        if payload.get('schema_version') != 2 or payload.get('aggregate', {}).get('dreamsim_version') != '0.2.1' or payload.get('aggregate', {}).get('dreamsim_type') != 'open_clip_vitb32':
                            blockers.append(f'Canonical metric schema/type/version differs at CSV line {index}')
                        if key in manifest_cells:
                            target_stems = {Path(p).stem for p in manifest_cells[key]['scoring_filenames']}
                            actual_stems = [r['image_stem'] for r in payload.get('per_image', [])]
                            if len(set(actual_stems)) != len(actual_stems) or not set(actual_stems) <= target_stems:
                                blockers.append(f'Canonical metric target identities differ at CSV line {index}')
                        if len(payload.get('per_image', [])) != row['n_scored']:
                            blockers.append(f'Raw metric count differs at CSV line {index}')
                        for name in ['psnr', 'ssim', 'lpips', 'dreamsim']:
                            values = [float(r[name]) for r in payload.get('per_image', [])]
                            if values and (not all(math.isfinite(v) for v in values) or abs(statistics.mean(values) - row[name]) > 1e-7):
                                blockers.append(f'Raw {name} mean differs at CSV line {index}')
                    elif row['n_scored']:
                        blockers.append(f'Scored canonical cell lacks accessible raw metric/hash at CSV line {index}')
                    rows.append(row)
                    environment_path = Path(row.get('output',manifest_cells.get(key,{}).get('output',''))) / 'environment.json'
                    if not environment_path.exists():
                        blockers.append(f'Training hardware environment absent at CSV line {index}')
                    else:
                        environment = json.loads(environment_path.read_text())
                        hardware.append(dict(cell_id=row['cell_id'],renderer=row['renderer'],gpu=environment.get('gpu','unknown'),environment_sha256=sha(environment_path)))
                except (ValueError, KeyError, TypeError) as error:
                    blockers.append(f'Invalid canonical CSV line {index}: {error}')
    else:
        blockers.append('Canonical results_v2/summary.csv is absent')
    if len(set(keys)) != len(keys):
        blockers.append('Canonical CSV has duplicate experiment combinations')
    missing = expected - set(keys)
    if missing:
        blockers.append(f'{len(missing)} of {len(expected)} canonical cells are not represented')
    states = {s: sum(r.get('status', '') == s for r in rows) for s in sorted({r.get('status', '') for r in rows})}
    unresolved = sum(r.get('status') not in ['complete', 'calibration_failed'] for r in rows)
    if unresolved:
        blockers.append(f'{unresolved} canonical cells remain pending, interrupted, runtime-failed or otherwise unresolved')
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if len({item['gpu'] for item in hardware}) > 1:
        blockers.append('Mixed training GPU models remain in the supplied cohort')
    controls_path = summary.parent / 'controls_verified.json'
    if not controls_path.exists():
        blockers.append('Executed canonical control audit is absent')
    else:
        controls = json.loads(controls_path.read_text())
        if not controls.get('passed') or len(controls.get('runs',[])) != len(expected):
            blockers.append('Executed canonical control audit does not pass for all 216 cells')
    authors = metadata.get('authors', [])
    if not authors or any(not a.get('name', '').strip() or not a.get('affiliation', '').strip() for a in authors):
        blockers.append('Human author names and affiliations are incomplete')
    if not manifest_path.exists():
        blockers.append('Frozen experiment_manifest_v2.json is absent')
    else:
        actual = {tuple(cell[f] for f in FIELDS) for cell in manifest.get('cells', [])}
        if actual != expected or len(manifest.get('cells', [])) != len(expected):
            blockers.append('Frozen production manifest differs from the expected 216-cell design')
    if human_path and human_path.exists():
        human = json.loads(human_path.read_text())
        human_rows = human.get('ratings', [])
        complete = [r for r in human_rows if r.get('reviewer') and r.get('reviewed') and r.get('severity') in [0, 1, 2, 3]]
        if not complete:
            blockers.append('No completed human ratings were supplied')
        if human.get('evidence_status') != 'canonical_v2':
            blockers.append('Human ratings are not explicitly tied to canonical_v2 evidence')
        if not summary.exists() or human.get('summary_sha256') != sha(summary):
            blockers.append('Human ratings do not identify the current canonical summary SHA-256')
    else:
        blockers.append('Canonical human-verification ratings are absent')
    report = dict(ready_for_final_release=not blockers, expected_cells=len(expected), represented_cells=len(set(keys)),
                  complete_scored_cells=sum(r.get('status') == 'complete' and r['n_scored'] > 0 for r in rows),
                  documented_calibration_failures=sum(r.get('status') == 'calibration_failed' for r in rows),
                  unresolved_cells=unresolved, status_counts=states, blockers=blockers,
                  missing_cells=[dict(zip(FIELDS, key)) for key in sorted(missing)],
                  raw_metric_checks=raw_checks, training_hardware=hardware,
                  executed_controls_sha256=sha(controls_path) if controls_path.exists() else None,
                  expected_dimensions=DIMENSIONS, scientific_scope='Two captures of one site; no independent-site replication',
                  scientific_limitations=['Two captures of one campus; no independent-site replication', 'Renderer-held-out targets remain visible to calibration', 'COLMAP conditional coverage is 8/10 and 3/30; missing targets prevent full-coverage ranking', 'Fixed 30000-update native recipes do not establish convergence or general representation-family effects', 'Training GPU balance does not equal calibration hardware balance or eliminate native CUDA nondeterminism'],
                  note='This mechanical gate tracks the frozen study scope, not an arXiv rule about experiment count. It does not establish scientific validity or imply arXiv acceptance.')
    return report, rows, metadata


def write_pilots(generated, evidence):
    for protocol, scene, filename, caption in [
        ('reconstruction', 't02', 'pilot_recreation.tex', 'Historical recreation, t02, 100\\% support; scored images occur in renderer fitting. Single seed; unmatched pilot controls.'),
        ('holdout', 't02', 'pilot_heldout.tex', 'Historical renderer-held-out, t02, 100\\% support; target-assisted calibration. Single seed; unmatched pilot controls.'),
        ('reconstruction', 't04', 'pilot_t04.tex', 'Historical recreation, t04, 100\\% support. COLMAP quality is conditional on 11/30 designated targets, so rows do not share evaluation support.')]:
        runs = sorted([r for r in evidence['runs'] if r['protocol'] == protocol and r['scene'] == scene and r['budget'] == 100], key=lambda r: r['row'])
        assert len(runs) == 6
        rows = [[tex(r['method']), f"{r['num_images']}/{10 if scene == 't02' else 30}"] +
                [f"{r['aggregate'][k]:.{2 if k == 'psnr' else 3}f}" for k in ['dreamsim', 'psnr', 'ssim', 'lpips']] for r in runs]
        (generated / filename).write_text(table(caption, ['Pipeline', '$n/N$', 'DreamSim $\\downarrow$', 'PSNR $\\uparrow$', 'SSIM $\\uparrow$', 'LPIPS $\\downarrow$'], rows, filename[:-4]))
    rows = []
    for protocol in ['reconstruction', 'holdout']:
        for method in [r['method'] for r in evidence['runs'] if r['scene'] == 't02' and r['budget'] == 100 and r['protocol'] == protocol]:
            runs = {r['budget']: r for r in evidence['runs'] if r['scene'] == 't02' and r['method'] == method and r['protocol'] == protocol}
            rows.append([tex(('Recreation' if protocol == 'reconstruction' else 'Held-out') + ': ' + method)] +
                        [f"{runs[b]['aggregate']['dreamsim']:.3f}" for b in [100, 90, 75]])
    (generated / 'pilot_budgets.tex').write_text(table('Historical t02 DreamSim across prefix budgets, single seed. All ten historical target identities are fixed within each track; these are not the revised FPS subsets.', ['Track and pipeline', '100\\%', '90\\%', '75\\%'], rows, 'tab:pilotbudgets'))


def write_canonical(generated, report, rows):
    status = (f"The canonical summary currently records {report['represented_cells']} planned combinations, "
              f"with {report['complete_scored_cells']} completed scored cells and "
              f"{report['documented_calibration_failures']} documented calibration failures "
              f"out of {report['expected_cells']} intended cells. "
              'Only completed measurements are shown; pending cells are not quality measurements or failures. '
              'These cells must pass provenance, coverage and completion checks before final release.\n')
    (generated / 'canonical_status.tex').write_text(status)
    grouped = defaultdict(list)
    for row in rows:
        if row.get('status') not in ['complete', 'calibration_failed']:
            continue
        grouped[tuple(row[k] for k in ['scene', 'track', 'budget', 'pose_source', 'renderer'])].append(row)
    if not grouped:
        (generated / 'canonical_tables.tex').write_text('% No canonical results available.\n')
        return
    rendered = []
    for key, group in sorted(grouped.items()):
        scored = [r for r in group if r['n_scored'] and r['dreamsim'] is not None and math.isfinite(r['dreamsim'])]
        dreamsim = '--' if not scored else f"{statistics.mean(r['dreamsim'] for r in scored):.3f}"
        if len(scored) > 1:
            dreamsim += f" $\\pm$ {statistics.stdev(r['dreamsim'] for r in scored):.3f}"
        support = ','.join(str(r['n_scored']) for r in sorted(group,key=lambda x:x['seed']))
        label = tex(' / '.join(map(str, key))) + r'\newline ' + tex(f'{len(scored)}/{len(group)} scored seeds; views {support}/{group[0]["n_designated"]}')
        secondary = ['--' if not scored else f"{statistics.mean(r[name] for r in scored):.{2 if name == 'psnr' else 3}f}" for name in ['psnr','ssim','lpips']]
        rendered.append([label, dreamsim] + secondary)
    (generated / 'canonical_tables.tex').write_text(table(
        'Available canonical v2 cells. Metrics average supplied scored seed means; DreamSim $\\pm$ is the sample standard deviation across those seeds. The support label retains each seed target count and its designated denominator. Partial groups are not complete three-seed estimates.',
        ['Capture / track / budget / source / renderer', 'DreamSim $\\downarrow$', 'PSNR $\\uparrow$', 'SSIM $\\uparrow$', 'LPIPS $\\downarrow$'], rendered, 'tab:canonical', long=True))


def write_current_core(generated, report, rows):
    core = [row for row in rows if row['budget']==100 and row['status']=='complete']
    payloads = {row['cell_id']:{item['image_stem']:item for item in json.loads(Path(row['metric_path']).read_text())['per_image']} for row in core}
    intersections, methods = {}, defaultdict(set)
    for row in core:
        key = (row['scene'],row['track'],row['seed'])
        stems = set(payloads[row['cell_id']])
        intersections[key] = stems if key not in intersections else intersections[key] & stems
        methods[key].add((row['pose_source'],row['renderer']))
    intersections = {key:value for key,value in intersections.items() if len(methods[key])==6}
    groups = defaultdict(list)
    for row in core:
        groups[(row['scene'],row['track'],row['pose_source'],row['renderer'])].append(row)
    rendered = []
    for key,group in sorted(groups.items()):
        actual = [row['dreamsim'] for row in group]
        common = [statistics.mean(payloads[row['cell_id']][stem]['dreamsim'] for stem in intersections[(row['scene'],row['track'],row['seed'])]) for row in group if (row['scene'],row['track'],row['seed']) in intersections and intersections[(row['scene'],row['track'],row['seed'])]]
        fmt = lambda values:'--' if not values else f'{statistics.mean(values):.4f}'+(f' $\\pm$ {statistics.stdev(values):.4f}' if len(values)>1 else '')
        counts = ','.join(str(row['n_scored']) for row in sorted(group,key=lambda x:x['seed']))
        common_counts = ','.join(str(len(intersections[(row['scene'],row['track'],row['seed'])])) if (row['scene'],row['track'],row['seed']) in intersections else 'pending' for row in sorted(group,key=lambda x:x['seed']))
        rendered.append([tex(' / '.join(key)),tex(counts+'/'+str(group[0]['n_designated'])),fmt(actual),tex(common_counts),fmt(common)])
    (generated/'canonical_core.tex').write_text(table(
        'Canonical full-budget measurements for the supplied cohort. Conditional and six-method-common DreamSim are means and sample standard deviations across training seeds 42/43/44. Counts are printed for each seed; the common set has 8 targets for t02 and 3 for t04. Full-target WRIVA/VGGT means remain visible. These are descriptive within-site measurements; training hardware is reported separately.',
        ['Capture / track / source / renderer','$n/N$','Conditional $D$','Common $n$','Common $D$'],rendered,'tab:canonicalcore',long=True))
    devices = sorted({item['gpu'] for item in report['training_hardware']})
    device_rows = [[tex(device)]+[str(sum(item['gpu']==device and item['renderer']==renderer for item in report['training_hardware'])) for renderer in ['nerfacto','splatfacto']] for device in devices]
    (generated/'hardware.tex').write_text(table('Recorded GPU model by renderer for the completed 216-cell cohort. Calibration execution hardware is separate from renderer-training hardware.', ['GPU','Nerfacto','Splatfacto'],device_rows,'tab:hardware'))


def write_renderer_contrasts(generated, rows):
    """Recompute descriptive contrasts on each exact six-method target set."""
    groups = defaultdict(list)
    for row in rows:
        if row['status'] == 'complete':
            groups[tuple(row[k] for k in ['scene','track','budget','seed'])].append(row)
    contrasts = defaultdict(list)
    for key, group in sorted(groups.items()):
        if len(group) != 6:
            continue
        values = {(row['pose_source'],row['renderer']):{item['image_stem']:item['dreamsim'] for item in json.loads(Path(row['metric_path']).read_text())['per_image']} for row in group}
        common = set.intersection(*(set(items) for items in values.values()))
        if not common:
            continue
        for pose in ['wriva','colmap','vggt']:
            delta = statistics.mean(values[(pose,'splatfacto')][stem]-values[(pose,'nerfacto')][stem] for stem in common)
            contrasts[key[:2]].append(delta)
    rendered = [[tex(' / '.join(key)), str(len(values)), str(sum(value < 0 for value in values)), f'{statistics.mean(values):+.4f}', f'{min(values):+.4f} to {max(values):+.4f}'] for key,values in sorted(contrasts.items())]
    (generated/'renderer_contrasts.tex').write_text(table('Descriptive Splatfacto-minus-Nerfacto DreamSim on six-method common targets (8/10 t02; 3/30 t04), across three budgets, three calibration sources and three seeds. Negative favors Splatfacto. Counts are correlated fits within one site, not independent scene replications.', ['Capture / track','Pairs','Splatfacto wins','Mean $\\Delta$','Range'],rendered,'tab:contrasts'))


def portable(source):
    problems = []
    for path in source.rglob('*.tex'):
        content = path.read_text()
        if '/scratch/' in content or '/sfs/' in content:
            problems.append(f'Absolute workspace path in {path.relative_to(source)}')
        for kind, target in re.findall(r'\\(input|includegraphics|bibliography)(?:\[[^\]]*\])?\{([^}]+)\}', content):
            suffix = '.tex' if kind == 'input' else '.bib' if kind == 'bibliography' else ''
            destination = source / (target if Path(target).suffix else target + suffix)
            if not destination.exists() or source not in destination.resolve().parents:
                problems.append(f'Missing/nonportable {kind}: {target}')
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ARTIFACTS / 'manuscript_harmonized_20261028')
    parser.add_argument('--summary', type=Path, default=CURRENT_COHORT / 'collection_recovery_v1/results/summary.csv')
    parser.add_argument('--metadata', type=Path, default=HERE / 'publication_metadata.json')
    parser.add_argument('--human-ratings', type=Path)
    parser.add_argument('--experiment-manifest', type=Path, default=CURRENT_COHORT / 'effective_manifest.json')
    parser.add_argument('--review-package', type=Path, default=ARTIFACTS / 'human_review_pilot')
    parser.add_argument('--canonical-review-package', type=Path, default=ARTIFACTS/'human_review_harmonized_20261028')
    parser.add_argument('--engine', type=Path, default=ARTIFACTS / 'tools/tectonic-0.17.0/tectonic')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--release', action='store_true', help='Refuse packaging unless all evidence/review gates pass; does not upload')
    args = parser.parse_args()
    output = args.output.resolve()
    if output == HERE.parents[1] or HERE.parents[1] in output.parents:
        parser.error('Build artifacts, including dataset figures, must remain outside the repository')
    output.mkdir(parents=True, exist_ok=True)
    report, canonical, metadata = readiness(args.summary, args.metadata, args.human_ratings, args.experiment_manifest)
    (output / 'readiness.json').write_text(json.dumps(report, indent=2) + '\n')
    if {item['gpu'] for item in report['training_hardware']} != {'NVIDIA RTX A6000'}:
        raise ValueError('The current manuscript describes all-A6000 training; supply the matching harmonized cohort. Historical source builds remain preserved separately.')
    if args.release and not report['ready_for_final_release']:
        print(json.dumps(dict(release='REFUSED', report=str(output/'readiness.json'), blockers=report['blockers']), indent=2))
        raise SystemExit(2)
    source = output / ('release_source' if args.release else 'working_source')
    generated = source / 'generated'
    generated.mkdir(parents=True, exist_ok=True)
    (source / 'figures').mkdir(exist_ok=True)
    for name in ['manuscript.tex', 'references.bib']:
        shutil.copyfile(HERE / name, source / name)
    spatial = HERE / 'figures/spatial_splits_v2.pdf'
    panel = args.review_package / 'panels/t02_holdout_100_image_000095.png'
    for original, name in [(spatial, 'spatial_splits_v2.pdf'), (panel, 'pilot_contact_sheet.png')]:
        if not original.exists():
            raise FileNotFoundError(f'Required figure absent: {original}')
        shutil.copyfile(original, source / 'figures' / name)
    canonical_panel = None
    if args.canonical_review_package:
        review_status = json.loads((args.canonical_review_package/'review_status.json').read_text())
        if review_status.get('evidence_status') != 'canonical_v2' or review_status.get('summary_sha256') != sha(args.summary):
            raise ValueError('Canonical figure package does not match the current metric summary')
        canonical_panel = args.canonical_review_package/'panels/t02_heldout_100_42_image_000030.png'
        if not canonical_panel.exists():
            raise FileNotFoundError(f'Canonical fixed-target figure absent: {canonical_panel}')
        shutil.copyfile(canonical_panel,source/'figures/canonical_contact_sheet.png')
    authors = metadata.get('authors', [])
    hardware_models = {item['gpu'] for item in report['training_hardware']}
    cohort_label = 'all-A6000 training' if hardware_models == {'NVIDIA RTX A6000'} else f'{len(hardware_models)} recorded training GPU models'
    author_text = r'\and '.join(tex(a['name']) + r'\\{\small ' + tex(a.get('affiliation', '')) + '}' for a in authors) if authors else 'Author information pending'
    keys = json.loads((args.review_package / 'keys/blind_key.json').read_text())['keys']
    panel_key = '; '.join(tex(r['code'] + ': ' + r['method']) for r in keys if r['panel_id'] == 't02_holdout_100_image_000095')
    (generated / 'metadata.tex').write_text(
        '\\newcommand{\\PaperAuthors}{' + author_text + '}\n' +
        '\\newcommand{\\PaperDate}{' + tex(metadata.get('date', date.today().isoformat())) + '}\n' +
        '\\newcommand{\\PaperStatus}{' + ('Author-reviewed manuscript' if args.release else f"Working manuscript: {report['complete_scored_cells']}/216 cells complete; {cohort_label}; human review pending") + '}\n' +
        '\\newcommand{\\PilotPanelKey}{' + panel_key + '}\n')
    count_rows = []
    for scene, pool, val, target in [('t02',85,5,10),('t04',255,15,30)]:
        for b in [100,90,75]:
            n = math.ceil(pool*b/100)
            count_rows.append([scene, f'{b}\\%', str(n), str(val), str(target), str(n+val+target), str(n)])
    (generated / 'counts.tex').write_text(table('Nominal v2 image counts. Calibration union equals recreation-fitting count in both tracks; actual registration coverage is reported separately.',
        ['Capture','Budget','Support','Val.','Targets','Recreation','Held-out'],count_rows,'tab:counts'))
    evidence_path = HERE / 'evidence_audit.json'
    evidence = json.loads(evidence_path.read_text())
    for run in evidence['runs']:
        if sha(run['source']) != run['source_sha256']:
            raise ValueError(f"Audited pilot metric changed: {run['source']}")
    write_pilots(generated, evidence)
    write_canonical(generated, report, canonical)
    write_current_core(generated, report, canonical)
    write_renderer_contrasts(generated, canonical)
    portability = portable(source)
    if portability:
        raise ValueError('\n'.join(portability))
    build = output / 'compiled'
    build.mkdir(exist_ok=True)
    compiled = False
    if args.compile or args.release:
        if not args.engine.exists():
            raise FileNotFoundError(f'Tectonic unavailable: {args.engine}; pass --engine PATH')
        process = subprocess.run([str(args.engine.resolve()), '--keep-intermediates', '--keep-logs', '--untrusted', '--outdir', str(build), 'manuscript.tex'], cwd=source, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output / 'compilation_output.txt').write_text(process.stdout)
        if process.returncode:
            (output/'machine_failure.json').write_text(json.dumps(dict(status='failed',operation='TeX_compilation',returncode=process.returncode,log=str(output/'compilation_output.txt')),indent=2)+'\n')
            print(process.stdout[-8000:])
            raise SystemExit(process.returncode)
        log = (build / 'manuscript.log').read_text(errors='replace')
        unresolved = ['undefined citations', 'There were undefined references', 'Citation `']
        if any(marker in log for marker in unresolved):
            raise ValueError('Unresolved references/citations in final compilation log')
        if (build / 'manuscript.bbl').exists():
            shutil.copyfile(build / 'manuscript.bbl', source / 'manuscript.bbl')
        shutil.copyfile(build / 'manuscript.pdf', output / ('manuscript_release.pdf' if args.release else 'manuscript_working.pdf'))
        compiled = True
    package_name = 'arxiv_release_source.tar.gz' if args.release else 'working_source_NOT_FOR_SUBMISSION.tar.gz'
    (source / 'README.txt').write_text('Paper 1 '+('release' if args.release else 'WORKING; NOT FOR SUBMISSION')+' source package.\nCompile manuscript.tex from this directory with PDFLaTeX/BibTeX or Tectonic.\nAll figures and generated tables are included. No experiment execution or network dataset access is needed to compile.\nReview readiness.json outside this archive for outstanding evidence requirements.\n')
    inputs = [Path(__file__).resolve(), HERE/'build_canonical_review.py', HERE/'manuscript.tex', HERE/'references.bib', evidence_path, spatial, panel]
    if canonical_panel:
        inputs += [canonical_panel,args.canonical_review_package/'review_status.json',args.canonical_review_package/'keys/provenance_manifest.json']
    inputs += [p for p in [HERE/'spatial_split_protocol_v2.md', HERE/'spatial_splits_t02_audit.json', HERE/'spatial_splits_t04_audit.json'] if p.exists()]
    inputs += [p for p in [args.summary,args.summary.parent/'controls_verified.json',args.summary.parent/'collection_status.json',args.summary.parent/'common_support.csv',args.summary.parent/'per_image.csv',args.metadata,args.experiment_manifest,args.human_ratings] if p and p.exists()]
    inputs += [p for p in [output/'preserved_prior_artifacts.json'] if p.exists()]
    provenance = dict(compiled=compiled, ready_for_final_release=report['ready_for_final_release'],
                      scientific_status='working completed diagnostic case study; see recorded training hardware, scientific limitations and pending human review' if not args.release else 'author-reviewed release',
                      inputs=[dict(path=str(p),sha256=sha(p)) for p in inputs],
                      source_files=[dict(path=str(p.relative_to(source)),sha256=sha(p)) for p in sorted(source.rglob('*')) if p.is_file()],
                      portability_errors=portability,
                      engine=str(args.engine),engine_sha256=sha(args.engine) if args.engine.exists() else None)
    (output/'build_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    with tarfile.open(output/package_name,'w:gz') as archive:
        for path in sorted(source.rglob('*')):
            if path.is_file():
                archive.add(path,arcname=str(path.relative_to(source)))
    (output/'machine_failure.json').unlink(missing_ok=True)
    print(json.dumps(dict(output=str(output),compiled=compiled,pdf=str(output/'manuscript_working.pdf') if compiled and not args.release else None,
                          package=str(output/package_name),ready_for_final_release=report['ready_for_final_release'],blockers=report['blockers']),indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        import sys
        try:
            index=sys.argv.index('--output');failure_output=Path(sys.argv[index+1])
        except (ValueError,IndexError):
            failure_output=ARTIFACTS/'manuscript_harmonized_20261028'
        failure_output.mkdir(parents=True,exist_ok=True)
        (failure_output/'machine_failure.json').write_text(json.dumps(dict(status='failed',operation='manuscript_build',error=repr(error),traceback=traceback.format_exc()),indent=2)+'\n')
        raise
