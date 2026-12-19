import torch
import pytest
from fsgr.research.guide_maps import feature_contrast, percentile_map, derive_map


def test_feature_contrast_ignores_positive_token_amplitude():
    torch.manual_seed(12)
    features = torch.randn(5, 6, 8)
    scale = torch.rand(5, 6, 1) * 100 + .1
    torch.testing.assert_close(feature_contrast(features), feature_contrast(features * scale))


def test_feature_boundary_has_contrast_but_constant_region_does_not():
    features = torch.zeros(4, 6, 2)
    features[:, :3, 0] = 1
    features[:, 3:, 1] = 1
    contrast = feature_contrast(features)
    assert torch.count_nonzero(contrast[:, :2]) == 0
    assert torch.count_nonzero(contrast[:, 4:]) == 0
    assert (contrast[:, 2:4] > 0).all()


def test_rank_ties_do_not_create_false_spatial_structure():
    result = percentile_map(torch.ones(3, 4), (9, 12))
    torch.testing.assert_close(result, torch.full((9, 12), .5))
    tied = percentile_map(torch.tensor([[0., 0., 1., 1.]]), (1, 4))
    torch.testing.assert_close(tied, torch.tensor([[.25, .25, .75, .75]]))


def test_rank_controls_share_distribution_and_mean_without_ties():
    a = torch.arange(20.).reshape(4, 5)
    b = a.flip(0, 1)
    ra, rb = (percentile_map(v, (4, 5)) for v in (a, b))
    torch.testing.assert_close(ra.sort().values.flatten().sort().values, rb.flatten().sort().values)
    assert ra.mean() == .5
    torch.testing.assert_close(rb, ra.flip(0, 1))


@pytest.mark.parametrize("kind", ["saliency_rank", "feature_contrast", "rgb_edges"])
def test_derived_guides_are_finite_and_bounded(kind):
    result = derive_map(kind, torch.randn(3, 4, 8), torch.rand(3, 28, 28), (28, 28))
    assert result.shape == (28, 28)
    assert torch.isfinite(result).all()
    assert result.min() >= 0 and result.max() <= 1
    assert abs(float(result.mean()) - .5) < 1e-6
