"""Prescribed same-state N/Z tensor comparison; not quality or release."""
import math
import torch


def compare(rows, *, atol, rtol):
    if set(rows) != {'N', 'Z'} or not 0 <= atol < float('inf') or not 0 <= rtol < float('inf'):
        raise ValueError('exact N/Z pair and finite tolerances required')
    n, z = rows['N'], rows['Z']
    for arm, row in rows.items():
        receipt = row['receipt']
        if receipt.get('arm') != arm or receipt.get('status') != 'OBSERVED_NEEDS_PAIRED_AUDIT':
            raise RuntimeError('wrong arm or probe status')
    nr, zr = n['receipt'], z['receipt']
    for key in ('capture', 'seed', 'repeat', 'step', 'first_state'):
        if not nr.get(key) and key not in ('repeat',): raise RuntimeError('missing identity: ' + key)
        if nr.get(key) != zr.get(key): raise RuntimeError('restore identity differs: ' + key)
    checks = {}
    checks['first_rgb_digest'] = nr['first_forward']['rgb_sha256'] == zr['first_forward']['rgb_sha256']
    checks['first_whole_loss_digest'] = nr['restored']['historical_loss_dict_sha256'] == zr['restored']['historical_loss_dict_sha256']
    checks['first_photo_digest'] = nr['first_forward']['photo']['sha256'] == zr['first_forward']['photo']['sha256']
    checks['first_photo_value'] = math.isclose(nr['first_forward']['photo']['value'], zr['first_forward']['photo']['value'], abs_tol=atol, rel_tol=rtol)
    checks['iteration_photo_value'] = math.isclose(nr['iteration_photo']['value'], zr['iteration_photo']['value'], abs_tol=atol, rel_tol=rtol)
    ng, zg = n['tensors']['applied_gradients'], z['tensors']['applied_gradients']
    if not ng or set(ng) != set(zg): raise RuntimeError('parameter gradient inventories differ')
    def compare_tensor(key, a, b):
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor) or a.shape != b.shape:
            raise RuntimeError('missing/incompatible tensor: ' + key)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all(): raise RuntimeError('nonfinite tensor')
        checks[key] = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    for key in ng: compare_tensor('parameter/' + key, ng[key], zg[key])
    for key in ('absolute', 'radii'):
        compare_tensor('adc/' + key, n['tensors']['adc_consumed'][key], z['tensors']['adc_consumed'][key])
    return {'status': 'PASS_NZ_COMPARISON' if all(checks.values()) else 'FAIL_NZ_COMPARISON',
            'checks': checks, 'atol': atol, 'rtol': rtol,
            'scope': 'same-state reference correctness; no quality or phase release'}
