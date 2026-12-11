"""Read-only B1 checkpoint/sidecar/teacher rehash; CPU Slurm only."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path('/sfs/gpfs/tardis/home/qzf7nj/nerf')
OLD = ROOT / 'local_artifacts/fsgr_research/20261105_reliable_allocation_v1/r3/campaign_v1'
OUT = Path(__file__).resolve().parent
TEACHER = Path('/home/qzf7nj/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9')
TEACHER_EXPECTED = {'model.safetensors': 'f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e',
                    'config.json': 'a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024 * 8), b''):
            h.update(block)
    return h.hexdigest()


def check(path, expected, role):
    try:
        actual = sha(path)
        return {'role': role, 'path': str(path), 'size_bytes': path.stat().st_size,
                'expected_sha256': expected, 'actual_sha256': actual,
                'status': 'PASS' if actual == expected else 'HASH_MISMATCH'}
    except (OSError, ValueError) as exc:
        return {'role': role, 'path': str(path), 'expected_sha256': expected,
                'status': 'READ_FAILURE', 'error': str(exc)}


def main():
    rows = []
    for capture in ('t02', 't04'):
        for seed in (42, 43):
            folder = OLD / capture / 'prefixes' / f'seed{seed}'
            meta_path = folder / 'paired_prefix.json'
            meta = json.loads(meta_path.read_text())
            for path, expected, role in ((Path(meta['checkpoint']), meta['checkpoint_sha256'], 'checkpoint'),
                                         (folder / 'sidecar.pt', meta['sidecar_sha256'], 'sidecar')):
                row = check(path, expected, role)
                row.update(capture=capture, seed=seed, metadata_path=str(meta_path), metadata_sha256=sha(meta_path))
                rows.append(row)
    for filename, expected in TEACHER_EXPECTED.items():
        rows.append(check(TEACHER / filename, expected, 'teacher_' + filename))
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'source_sha256': sha(Path(__file__).resolve()),
              'status': 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'FAIL',
              'scope': 'file identity only; no restored-state, teacher-extraction provenance or model correctness',
              'rows': rows}
    out = OUT / ('RESULTS_' + str(os.environ.get('SLURM_JOB_ID', 'NO_SLURM')) + '.json')
    with out.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps({'output': str(out), 'status': result['status'], 'row_count': len(rows)}))
    if result['status'] != 'PASS':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
