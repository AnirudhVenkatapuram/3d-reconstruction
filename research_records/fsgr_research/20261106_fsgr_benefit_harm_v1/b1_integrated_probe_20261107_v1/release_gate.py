"""Fail-closed correctness gate. No B1 approval has been issued."""
import hashlib
import json
from pathlib import Path

# A reviewed, NEW source version must pin the actual master release receipt.
# User requests and a self-authored JSON file are not a B1 PASS receipt.
APPROVED_RECEIPT_SHA256 = None


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def check(receipt_path, spec_path):
    if APPROVED_RECEIPT_SHA256 is None:
        raise RuntimeError('NOT RELEASED: no master B1 approval receipt pinned')
    if sha256(receipt_path) != APPROVED_RECEIPT_SHA256:
        raise RuntimeError('master approval receipt digest mismatch')
    receipt = json.loads(Path(receipt_path).read_text())
    spec_hash = sha256(spec_path)
    spec = json.loads(Path(spec_path).read_text())
    if receipt.get('decision') != 'PASS_B1_RELEASE_B2_CORRECTNESS_ONLY':
        raise RuntimeError('approval does not release B2 correctness')
    if receipt.get('spec_sha256') != spec_hash or spec.get('status') != 'FROZEN_B2_CORRECTNESS':
        raise RuntimeError('approved spec identity or status differs')
    if spec.get('phase') != 'B2_CORRECTNESS' or spec.get('start_step') != 1001 or spec.get('steps') != 1:
        raise RuntimeError('only one restored step 1001 is allowed')
    if spec.get('arm') not in ('C00', 'C10', 'C01', 'C11') or spec.get('context') != 'off':
        raise RuntimeError('unsupported correctness arm or map context')
    if spec.get('capture') not in ('t02', 't04') or spec.get('seed') not in (42, 43):
        raise RuntimeError('unsupported capture or seed')
    repeat = spec.get('repeat')
    if type(repeat) is not int or repeat not in (0, 1):
        raise RuntimeError('unsupported repeat')
    expected_task = f"B2_{spec['capture']}_s{spec['seed']}_r{repeat}_{spec['arm']}_off_splatfacto_vggt"
    if spec.get('task_id') != expected_task:
        raise RuntimeError('task identity does not match frozen row')
    seconds = spec.get('max_gpu_seconds')
    if type(seconds) is not int or not 0 < seconds <= 14400:
        raise RuntimeError('correctness budget is invalid')
    inputs = spec.get('source_and_input_sha256')
    if not isinstance(inputs, dict) or not inputs:
        raise RuntimeError('source and input hash lock is required')
    for path, expected in inputs.items():
        if not Path(path).is_absolute() or not isinstance(expected, str) or len(expected) != 64:
            raise RuntimeError('source/input pin is invalid')
        if sha256(path) != expected:
            raise RuntimeError('source/input hash mismatch: ' + path)
    return spec, receipt
