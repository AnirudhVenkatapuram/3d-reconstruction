import hashlib
import json
import numpy as np
import pytest
import torch
from fsgr.depth_guidance import DepthCache, global_local_depth_loss


def test_nonflat_affine_depths_agree_and_flat_prediction_has_finite_gradient():
    torch.manual_seed(9)
    target = 1+torch.rand(64, 64)*2
    mask = torch.ones_like(target, dtype=torch.bool)
    transformed = (2*target+5).requires_grad_(True)
    loss, _ = global_local_depth_loss(transformed, target, mask)
    assert abs(float(loss)) < 1e-10
    constant = torch.ones_like(target, requires_grad=True)
    value, _ = global_local_depth_loss(constant, target, mask)
    gradient = torch.autograd.grad(value, constant)[0]
    assert torch.isfinite(value) and torch.isfinite(gradient).all()
    assert gradient.norm() > 0


def test_invalid_target_pixels_cannot_change_normalization_or_gradient():
    target = 1+torch.rand(64, 64)
    mask = torch.ones_like(target, dtype=torch.bool);mask[:8] = False
    altered = target.clone();altered[:8] = float('nan')
    prediction = torch.rand(32, 32, requires_grad=True)+1
    a, _ = global_local_depth_loss(prediction, target, mask)
    b, _ = global_local_depth_loss(prediction, altered, mask)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(a, prediction)[0], torch.autograd.grad(b, prediction)[0], rtol=0, atol=0)
    with pytest.raises(ValueError, match="no valid"):
        global_local_depth_loss(prediction, target, torch.zeros_like(mask))


def test_depth_cache_rejects_nontraining_or_changed_targets(tmp_path):
    target=tmp_path/'a.npz'
    np.savez_compressed(target, depth=np.ones((64,64)), mask=np.ones((64,64),bool))
    entry=dict(npz='a.npz',sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (tmp_path/'index.json').write_text(json.dumps(dict(training_only=False,entries=dict(a=entry))))
    with pytest.raises(ValueError, match="training-only"):
        DepthCache(tmp_path)
    (tmp_path/'index.json').write_text(json.dumps(dict(training_only=True,entries=dict(a=entry))))
    cache=DepthCache(tmp_path);depth,mask=cache.load('a',torch.device('cpu'))
    assert torch.equal(depth,torch.ones(64,64)) and mask.all()
    target.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match="changed"):
        DepthCache(tmp_path).load('a',torch.device('cpu'))
