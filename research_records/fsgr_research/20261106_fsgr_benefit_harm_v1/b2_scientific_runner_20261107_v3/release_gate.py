"""Strictly unreleased B2 scientific-fit authorization boundary."""
import hashlib
import json
from pathlib import Path
import launch_authority


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def check(receipt_path, spec_path):
    if launch_authority.MASTER_RELEASE_RECEIPT_SHA256 is None:
        raise RuntimeError('NOT RELEASED: no master B2 scientific release pinned')
    if sha256(receipt_path) != launch_authority.MASTER_RELEASE_RECEIPT_SHA256:
        raise RuntimeError('master scientific release receipt changed')
    receipt, spec = (json.loads(Path(p).read_text()) for p in (receipt_path, spec_path))
    if receipt.get('decision') != 'PASS_B2_CORRECTNESS_RELEASE_FIXED_ARRAY' or receipt.get('spec_sha256') != sha256(spec_path):
        raise RuntimeError('B2 correctness did not release this scientific spec')
    if spec.get('status') != 'FROZEN_B2_SCIENTIFIC' or spec.get('phase') != 'B2':
        raise RuntimeError('frozen B2 scientific spec required')
    if (spec.get('start_step'), spec.get('end_step'), spec.get('steps')) != (1001, 29999, 28999):
        raise RuntimeError('fixed late-onset B2 training schedule required')
    if spec.get('capture') not in ('t02', 't04') or spec.get('seed') not in (42, 43) or type(spec.get('repeat')) is not int or spec['repeat'] not in (0, 1):
        raise RuntimeError('unsupported B2 row')
    if spec.get('arm') not in ('N', 'Z', 'C00', 'C10', 'C01', 'C11') or spec.get('context') != 'off':
        raise RuntimeError('unsupported B2 arm/context')
    task_id = f"B2_{spec['capture']}_s{spec['seed']}_r{spec['repeat']}_{spec['arm']}_off_splatfacto_vggt"
    if spec.get('task_id') != task_id: raise RuntimeError('B2 row identity mismatch')
    if spec.get('selection_policy') != 'FIXED_FINAL_STEP_NO_QUALITY_SELECTION' or spec.get('evaluation_split') != 'validation':
        raise RuntimeError('fixed final checkpoint and validation-only evaluation required')
    if spec.get('max_fit_gpu_seconds') != 3600:
        raise RuntimeError('B2 per-fit cap includes scoring and is exactly one GPU-hour')
    for field in ('correctness_receipt_path', 'calibration_receipt_path'):
        path = spec.get(field); digest = spec.get(field.replace('_path', '_sha256'))
        if not path or not digest or sha256(path) != digest:
            raise RuntimeError('required frozen correctness/calibration receipt missing: ' + field)
        if receipt.get(field.replace('_path', '_sha256')) != digest:
            raise RuntimeError('master release does not bind required evidence: ' + field)
    pins = spec.get('source_and_input_sha256')
    if not isinstance(pins, dict) or not pins: raise RuntimeError('complete source/input lock required')
    for path, expected in pins.items():
        if not Path(path).is_absolute() or not isinstance(expected, str) or len(expected) != 64 or sha256(path) != expected:
            raise RuntimeError('source/input hash mismatch: ' + str(path))
    return spec, receipt
