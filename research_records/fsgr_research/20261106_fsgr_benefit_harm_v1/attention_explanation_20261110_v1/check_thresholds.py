"""Check histogram/mean, invisible population and RNG invariants on varied inputs."""
import torch
from intervention import threshold_options

for n in (1, 2, 101, 10000):
    generator = torch.Generator().manual_seed(91)
    aligned = 0.0008 + .0002 * torch.rand(n, generator=generator)
    error = 0.0008 + .0002 * torch.rand(n, generator=generator)
    observed = torch.arange(n) % 3 != 1
    rng = torch.get_rng_state().clone()
    options = threshold_options(aligned, error, observed, 532)
    assert torch.equal(rng, torch.get_rng_state()), 'global RNG consumed'
    assert torch.equal(options['aligned'], aligned)
    assert torch.equal(options['permuted'][observed].sort().values,
                       aligned[observed].sort().values)
    assert options['uniform'][observed].unique().numel() == 1
    for value in options.values():
        assert torch.allclose(value[observed].mean(), aligned[observed].mean(), rtol=1e-5,atol=1e-12)
        assert torch.equal(value[~observed], aligned[~observed])
    ratios = options['error_only'][observed] / error[observed]
    assert torch.allclose(ratios, ratios[0].expand_as(ratios))
try:
    threshold_options(torch.ones(3),torch.ones(3),torch.zeros(3,dtype=torch.bool),0)
except RuntimeError:
    pass
else:
    raise AssertionError('unobserved population accepted')
print('PASS: four population sizes, histogram, actual mean threshold, invisibility, error ranks, RNG and empty visibility')
