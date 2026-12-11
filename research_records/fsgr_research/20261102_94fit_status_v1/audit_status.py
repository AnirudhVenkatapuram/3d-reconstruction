"""Read-only AUTH-94 status and completed-endpoint audit. No submissions."""
from pathlib import Path
import collections
import datetime
import hashlib
import json
import re
import subprocess

ROOT = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
OUT = Path(__file__).resolve().parent
REPORT = ROOT / '20261101_component_attribution_v1'
STAGES = {
    'growth_t02': '20261101_t02_paired_growth_attribution_v1',
    'growth_t04': '20261101_t04_paired_growth_attribution_v1',
    'feature_interactions': '20261101_feature_interactions_replication_v1',
    'feature_graph_zero': '20261101_feature_graph_zero_control_v1',
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    if (OUT / 'STATUS.json').exists():
        raise RuntimeError('Preserve this snapshot; copy script to a new dated directory to refresh.')
    started = now()
    declaration = read(REPORT / 'NEW_CAMPAIGN_DECLARATION.json')
    executions = {k: read(ROOT / v / 'execution.json') for k, v in STAGES.items()}
    ids = [v['job_id'] for e in executions.values() for v in e['jobs'].values()]
    final = read(REPORT / 'ATTRIBUTION_REPORT_SUBMISSION.json')['job_id']
    ids.append(final)
    command = ['sacct', '-X', '-j', ','.join(ids), '-n', '-P',
               '-o', 'JobID,State,ExitCode,Elapsed,Account']
    raw = subprocess.run(command, check=True, text=True, capture_output=True).stdout
    (OUT / 'sacct.txt').write_text(raw)
    states = {}
    for line in raw.splitlines():
        fields = line.split('|')
        if len(fields) < 5:
            continue
        job, state, exitcode, elapsed, account = fields[:5]
        item = dict(state=state, exitcode=exitcode, elapsed=elapsed, account=account)
        grouped = re.fullmatch(r'(\d+)_\[([^]]+)\]', job)
        if grouped:
            base, ranges = grouped.groups()
            for part in ranges.split('%')[0].split(','):
                lo, _, hi = part.partition('-')
                for index in range(int(lo), int(hi or lo) + 1):
                    states[f'{base}_{index}'] = item
        else:
            states[job] = item
    rows, blocks = [], []
    checked_pngs = set()
    gt_by_view, targets_by_scope, dreamsim_source = {}, {}, None
    for block, name in STAGES.items():
        stage = ROOT / name
        assert sha(stage / 'PLAN.json') == declaration['stages'][block]['plan_sha256']
        plan = read(stage / 'PLAN.json')
        execution = executions[block]
        growth = block.startswith('growth')
        block_rows = []
        for index, task in enumerate(plan['tasks']):
            directory = (stage / 'full' / f'seed{task["seed"]}' / task['arm'] if growth
                         else Path(plan['cases'][task['case']]) / task['arm'])
            job = execution['jobs']['full']['job_id'] + '_' + str(index)
            scheduler = states.get(job, dict(state='UNKNOWN'))
            row = dict(task)
            row.update(block=block, design_block=task.get('block'),
                       task_index=index, job_id=job, directory=str(directory),
                       scheduler=scheduler, endpoint_status='not_complete')
            audit_path = directory / ('PAIRED_AUDIT.json' if growth else 'component_audit.json')
            metric_path = directory / 'validation/metrics_dreamsim.json'
            row['audit_exists'], row['metrics_exist'] = audit_path.exists(), metric_path.exists()
            if audit_path.exists() and metric_path.exists():
                try:
                    audit, metrics = read(audit_path), read(metric_path)
                    assert audit['status'] == 'passed'
                    assert audit.get('final_step', audit.get('iterations', 0) - 1) == 29999
                    assert metrics['step'] == 29999 and metrics['split'] == 'validation'
                    assert not metrics['reporting_test_scored'] and not audit['reporting_test_scored']
                    assert audit['gpu'] == 'NVIDIA RTX A6000'
                    assert scheduler.get('account') == 'ml_at_uva'
                    if growth:
                        assert audit['full_state_verified']
                        expected = 'SplatfactoModel' if task['arm'].startswith('native') else 'FsgrModel'
                        assert audit['actual_model_class'].endswith(expected)
                    else:
                        assert audit['native_initialization_identical']
                        assert audit['algorithmic_point_cap'] is False
                    if block == 'feature_graph_zero':
                        assert audit['statistics']['zero_feature_gradient_steps'] == 30000
                        assert audit['statistics']['actual_feature_rgb_gradient_norm_after_zero'] == 0
                    capture = plan.get('capture', 't02')
                    target_ids = sorted(x['image_stem'] for x in metrics['per_image'])
                    scope = (capture, task.get('protocol', 'heldout'))
                    assert target_ids == targets_by_scope.setdefault(scope, target_ids)
                    source = metrics['dreamsim_source']
                    stable_source = {key: source[key] for key in
                                     ['dreamsim_version', 'dreamsim_type', 'parameter_sha256']}
                    if dreamsim_source is None:
                        dreamsim_source = stable_source
                    assert stable_source == dreamsim_source
                    for image in metrics['per_image']:
                        key = (capture, image['image_stem'])
                        assert image['ground_truth_sha256'] == gt_by_view.setdefault(key, image['ground_truth_sha256'])
                        for prefix, digest in [('pred', 'prediction_sha256'), ('gt', 'ground_truth_sha256')]:
                            path = directory / 'validation/pairs' / f'{prefix}_{image["image_stem"]}.png'
                            assert sha(path) == image[digest]
                            checked_pngs.add(str(path))
                    row.update(endpoint_status='verified_complete', final_step=29999,
                               scored_views=len(target_ids), metric_sha256=sha(metric_path),
                               audit_sha256=sha(audit_path))
                except Exception as error:
                    row.update(endpoint_status='audit_failed', error=repr(error))
            block_rows.append(row)
            rows.append(row)
        counts = collections.Counter(x['scheduler']['state'] for x in block_rows)
        blocks.append(dict(block=block, stage=str(stage), planned=len(block_rows),
                           scheduler_counts=dict(counts),
                           verified_complete=sum(x['endpoint_status'] == 'verified_complete' for x in block_rows),
                           audit_failed=sum(x['endpoint_status'] == 'audit_failed' for x in block_rows),
                           jobs={k: dict(job_id=v['job_id'], **states.get(v['job_id'], {}))
                                 for k, v in execution['jobs'].items()},
                           collector_output_exists=(stage / 'RESULTS.json').exists()))
    assert len(rows) == 94
    result = dict(started_utc=started, finished_utc=now(), planned=94,
                  scheduler_counts=dict(collections.Counter(x['scheduler']['state'] for x in rows)),
                  verified_complete=sum(x['endpoint_status'] == 'verified_complete' for x in rows),
                  audit_failed=sum(x['endpoint_status'] == 'audit_failed' for x in rows),
                  rehashed_scored_pngs=len(checked_pngs), blocks=blocks, rows=rows,
                  final_collector=dict(job_id=final, **states.get(final, {})),
                  combined_results_exist=(REPORT / 'NEW_ATTRIBUTION_RESULTS.json').exists(),
                  reporting_test_scored=False, training_submitted=False,
                  audit_script_sha256=sha(__file__),
                  interpretation='Execution and integrity snapshot; no new method-quality or significance claim.')
    (OUT / 'STATUS.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# AUTH-94 status snapshot', '', f'UTC: {result["finished_utc"]}', '',
             '| Block | Planned | Verified final endpoints | Scheduler states |',
             '|---|---:|---:|---|']
    for block in blocks:
        lines.append(f'| {block["block"]} | {block["planned"]} | {block["verified_complete"]} | {block["scheduler_counts"]} |')
    lines += ['', f'Total verified: {result["verified_complete"]}/94; audit failures: {result["audit_failed"]}; '
              f'scored PNG hashes checked: {len(checked_pngs)}.', '',
              'Read-only snapshot. No new training, scoring, cancellation or method selection. '
              'Per-task state, paths and missing outputs are retained in STATUS.json; scheduler evidence is sacct.txt.']
    (OUT / 'STATUS.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['rows', 'blocks']}, indent=2))
    for block in blocks:
        print(block['block'], block['verified_complete'], block['scheduler_counts'])
    for row in rows:
        if row['endpoint_status'] == 'audit_failed':
            print('AUDIT_FAILURE', row['job_id'], row['error'])


if __name__ == '__main__':
    main()
