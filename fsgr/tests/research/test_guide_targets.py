import pytest
import torch

from fsgr.research.pilot import Guide


def make_guide():
    guide=Guide.__new__(Guide)
    guide.matched=True;guide.targets={}
    def tokens(rgb):
        return rgb.reshape(1,1,-1,3)*2
    guide.tokens=tokens
    return guide


def test_matched_target_uses_detached_gt_and_preserves_pred_gradient(monkeypatch):
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    guide=make_guide()
    gt=torch.rand(2,2,3)
    pred=(gt*.8).requires_grad_(True)
    loss=guide.loss(pred,'frame',gt)
    loss.backward()
    assert pred.grad is not None and pred.grad.norm()>0
    assert not guide.targets['frame'].requires_grad
    torch.testing.assert_close(guide.loss(gt,'frame',gt),torch.tensor(0.),atol=1e-6,rtol=0)


def test_matched_guide_refuses_missing_ground_truth(monkeypatch):
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    with pytest.raises(ValueError,match='actual GT'):
        make_guide().target('frame')
