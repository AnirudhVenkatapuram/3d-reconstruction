"""CPU Slurm byte rehash for metadata-only discovery binding catalogs.

No images are rendered or scored. No GPU or scientific task is submitted.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import traceback
from catalog import sha, stat_signature, write_once


def validate_cpu_job():
    jid = os.environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch(r'\d+', jid) or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU Slurm job with CUDA hidden required')
    p = subprocess.run(['scontrol', 'show', 'job', '-o', jid], text=True,
                       capture_output=True, timeout=20, check=True)
    fields = dict(tok.split('=', 1) for tok in p.stdout.strip().split() if '=' in tok)
    if fields.get('JobId') != jid or fields.get('JobState') != 'RUNNING' or fields.get('Account') != 'ml_at_uva':
        raise RuntimeError('incorrect job/account/state')
    if fields.get('Partition') not in ('standard', 'standard-rivanna'):
        raise RuntimeError('standard CPU partition required')
    if not fields.get('AllocTRES') or re.search(r'(?:^|,)gres/gpu(?::[^=,]+)?=', fields['AllocTRES']):
        raise RuntimeError('GPU allocation is forbidden')
    return jid


def verify_catalog(catalog, *, cached_hashes):
    if catalog.get('schema') != 'B2_BINDING_CATALOG_DRAFT_V1' or catalog.get('new_input_bytes_rehashed') is not False:
        raise RuntimeError('expected metadata-only draft catalog')
    verified = copy.deepcopy(catalog)
    n = 0
    def check(identity, expected):
        nonlocal n
        path = identity['path']
        if stat_signature(path) != identity: raise RuntimeError('file metadata changed before hashing: ' + path)
        if path not in cached_hashes: cached_hashes[path] = sha(path)
        if cached_hashes[path] != expected: raise RuntimeError('content hash differs: ' + path)
        if stat_signature(path) != identity: raise RuntimeError('file metadata changed while hashing: ' + path)
        n += 1
    for row in catalog['train'].values():
        check(row['image'], row['image_sha256_from_audit'])
        check(row['guide'], row['guide_sha256_from_audit'])
    for row in catalog['teacher_files'].values(): check(row['file'], row['sha256_from_audit'])
    verified['new_input_bytes_rehashed'] = True
    return verified, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draft-t02', type=Path, required=True); p.add_argument('--draft-t04', type=Path, required=True)
    p.add_argument('--sha-t02', required=True); p.add_argument('--sha-t04', required=True)
    p.add_argument('--output-root', type=Path, required=True); args = p.parse_args()
    jid = validate_cpu_job()
    root = args.output_root.resolve(strict=True); out = root / ('cpu_rehash_' + jid)
    out.mkdir(mode=0o700, exist_ok=False)
    report = {'status': 'ERROR', 'slurm_job_id': jid, 'gpu_used': False, 'scenes': {}}
    try:
        cache = {}
        for scene, path, expected in (('t02', args.draft_t02, args.sha_t02), ('t04', args.draft_t04, args.sha_t04)):
            if sha(path) != expected: raise RuntimeError('draft catalog changed: ' + scene)
            data = json.loads(path.read_text())
            if data.get('scene') != scene: raise RuntimeError('catalog scene mismatch')
            verified, count = verify_catalog(data, cached_hashes=cache)
            verified['byte_rehash_job_id'] = jid
            verified['byte_rehash_source_catalog_sha256'] = expected
            target = out / ('CATALOG_' + scene + '_VERIFIED.json')
            write_once(target, verified)
            report['scenes'][scene] = {'status': 'PASS_BYTES', 'files_checked': count,
                                       'catalog': str(target), 'catalog_sha256': sha(target)}
        report['status'] = 'PASS_BYTES_ONLY_NOT_B1_RELEASE'
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write_once(out/'RESULT.json', report)


if __name__ == '__main__': main()
