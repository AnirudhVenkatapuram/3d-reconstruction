"""Compare four captured CPU tensor sets, after separate released probes.

No results currently exist. This is not a quality analysis or phase decision.
"""
import torch

ARMS = ('C00', 'C10', 'C01', 'C11')


def compare(rows, *, atol, rtol):
    if set(rows) != set(ARMS) or not 0 <= atol < float('inf') or not 0 <= rtol < float('inf'):
        raise ValueError('exact four-arm set and finite nonnegative tolerances required')
    reference = rows['C00']['receipt']
    if reference.get('status') != 'OBSERVED_NEEDS_PAIRED_AUDIT':
        raise RuntimeError('reference probe did not complete')
    identity = tuple(reference.get(k) for k in ('capture', 'seed', 'step'))
    if identity[0] not in ('t02', 't04') or identity[1] not in (42, 43) or identity[2] != 1001:
        raise RuntimeError('unsupported probe identity')
    for arm, row in rows.items():
        receipt = row['receipt']
        if receipt.get('status') != 'OBSERVED_NEEDS_PAIRED_AUDIT' or receipt.get('arm') != arm:
            raise RuntimeError('probe arm or status differs')
        if tuple(receipt.get(k) for k in ('capture', 'seed', 'step')) != identity:
            raise RuntimeError('probe identities differ')
        if receipt.get('first_state') != reference.get('first_state') or not receipt.get('first_state'):
            raise RuntimeError('restored complete-state digests differ or absent')
    checks = {}
    def equal(label, x, y):
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor) or x.shape != y.shape:
            raise RuntimeError('missing or incompatible tensor: ' + label)
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise RuntimeError('nonfinite tensor: ' + label)
        checks[label] = bool(torch.allclose(x, y, atol=atol, rtol=rtol))
    def gradients(a, b):
        x, y = rows[a]['tensors']['applied_gradients'], rows[b]['tensors']['applied_gradients']
        if not x or set(x) != set(y): raise RuntimeError('parameter gradient inventories differ')
        for key in x: equal('parameters/' + a + '/' + b + '/' + key, x[key], y[key])
    gradients('C00', 'C01')
    gradients('C10', 'C11')
    for arm in ARMS:
        captures = rows[arm]['tensors']['captures']
        if len(captures) != 2: raise RuntimeError('two captures required per arm')
        desired = captures[0 if arm in ('C00', 'C10') else 1]['absolute']
        equal('consumed/' + arm, rows[arm]['tensors']['adc_consumed']['absolute'], desired)
        for i in (0, 1):
            for name in ('signed', 'absolute', 'radii'):
                equal('same_state_capture/' + arm + '/' + str(i) + '/' + name,
                      captures[i][name], rows['C00']['tensors']['captures'][i][name])
    manipulated = rows['C00']['tensors']['captures']
    if torch.equal(manipulated[0]['signed'], manipulated[1]['signed']):
        raise RuntimeError('feature manipulation was zero')
    return {'status': 'PASS_COMPARISON' if all(checks.values()) else 'FAIL_COMPARISON',
            'checks': checks, 'atol': atol, 'rtol': rtol,
            'scope': 'same-state gradient/ADC only; not held-out quality or a B2 release'}
