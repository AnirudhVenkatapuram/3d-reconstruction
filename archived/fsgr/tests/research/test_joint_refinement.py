import numpy as np
import pytest
import torch
from gsplat.strategy import DefaultStrategy

from fsgr.research.joint_refinement import (
    JointRefinementGate, RefinementSnapshot, anchor_pairs, refinement_digest, trust_decision,
)


def field():
    parameters = torch.nn.ParameterDict(dict(
        means=torch.nn.Parameter(torch.arange(12.).reshape(4, 3)),
        scales=torch.nn.Parameter(torch.log(torch.tensor([[.01]*3, [.2]*3, [.01]*3, [.01]*3]))),
        quats=torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]]*4)),
        opacities=torch.nn.Parameter(torch.tensor([[0.], [0.], [0.], [-10.]])),
    ))
    optimizers = {name: torch.optim.Adam([value], lr=.001) for name, value in parameters.items()}
    for name, parameter in parameters.items():
        parameter.grad = torch.ones_like(parameter)
        optimizers[name].step()
        optimizers[name].zero_grad()
    strategy = DefaultStrategy(grow_grad2d=.5, grow_scale3d=.1,
                               refine_scale2d_stop_iter=0, prune_opa=.1)
    state = dict(grad2d=torch.tensor([1., 1., 0., 0.]), count=torch.ones(4),
                 scene_scale=1., research_prefix_ancestor=torch.arange(4))
    return parameters, optimizers, state, strategy


def proposal(parameters, optimizers, state, strategy):
    grow = strategy._grow_gs(parameters, optimizers, state, 1100)
    prune = strategy._prune_gs(parameters, optimizers, state, 1100)
    return grow, prune


def test_native_transaction_rollback_restores_objects_moments_lineage_and_rng():
    p, o, s, strategy = field()
    before = refinement_digest(p, o, s)
    snapshot = RefinementSnapshot(p, o, s)
    assert proposal(p, o, s, strategy) == ((1, 1), 1)
    assert refinement_digest(p, o, s) != before
    snapshot.restore(p, o, s)
    assert refinement_digest(p, o, s) == before
    assert all(p[name] is value for name, value in snapshot.params.items())
    assert all(opt.param_groups[0]['params'][0] is p[name] for name, opt in o.items())


def test_unbounded_commit_equals_repeated_native_operation_at_identical_state():
    p, o, s, strategy = field()
    snapshot = RefinementSnapshot(p, o, s)
    first = proposal(p, o, s, strategy)
    expected = refinement_digest(p, o, s)
    snapshot.restore(p, o, s)
    assert proposal(p, o, s, strategy) == first
    assert refinement_digest(p, o, s) == expected


def test_snapshot_supports_multiple_rollbacks_without_aliasing_its_state_dicts():
    p, o, s, strategy = field()
    snapshot = RefinementSnapshot(p, o, s)
    initial = refinement_digest(p, o, s)
    for _ in range(3):
        proposal(p, o, s, strategy)
        snapshot.restore(p, o, s)
        assert refinement_digest(p, o, s) == initial


def test_trust_bound_is_per_view_and_unbounded_control_removes_only_gate():
    before = [torch.full((2, 2, 3), .4), torch.full((2, 2, 3), .2)]
    target = [torch.zeros_like(before[0]), torch.zeros_like(before[1])]
    after = [x+.04 for x in before]
    accepted, diagnostic = trust_decision(before, after, target)
    assert accepted
    assert all(float((b-t).abs().mean()) <= float((a-t).abs().mean())*1.25+1e-7
               for a, b, t in zip(before, after, target))
    after[1] = before[1]+.08
    assert not trust_decision(before, after, target)[0]
    assert trust_decision(before, after, target, float('inf'))[0]


def test_zero_residual_has_fixed_floor_and_nonfinite_data_never_commits():
    zero = [torch.zeros(1, 1, 3), torch.zeros(1, 1, 3)]
    assert trust_decision(zero, zero, zero)[0]
    assert not trust_decision(zero, [x+1e-4 for x in zero], zero)[0]
    bad = [torch.full_like(zero[0], float('nan')), zero[1]]
    with pytest.raises(FloatingPointError):
        trust_decision(zero, bad, zero, float('inf'))


def test_farthest_fitting_anchors_are_deterministic_distinct_and_tie_stable():
    centers = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0.]])
    assert anchor_pairs(centers).tolist() == [1, 2, 1]
    assert anchor_pairs(np.zeros((2, 3))).tolist() == [1, 0]
    with pytest.raises(ValueError):
        anchor_pairs(np.zeros((1, 3)))


@pytest.mark.parametrize('threshold,accepted', [(.25, False), (float('inf'), True)])
def test_joint_callback_commits_or_restores_whole_batch(tmp_path, monkeypatch, threshold, accepted):
    from types import SimpleNamespace
    from fsgr.research import joint_refinement as implementation
    p, o, state, strategy = field()
    before = refinement_digest(p, o, state)
    model = SimpleNamespace(strategy=strategy)
    cameras = SimpleNamespace(camera_to_worlds=torch.tensor(
        [[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
         [[1., 0., 0., 1.], [0., 1., 0., 0.], [0., 0., 1., 0.]]]))
    dm = SimpleNamespace(train_cameras=cameras, train_unseen_cameras=[0, 1], cached_train=[{}, {}])
    gate = JointRefinementGate(model, dm, tmp_path, threshold, prove=True)
    gate.images = lambda step: ([0, 1], [None, None], [torch.zeros(1, 1, 3)]*2, [torch.ones(1, 1, 3)]*2)
    monkeypatch.setattr(implementation, 'preview', lambda model, camera: torch.ones(1, 1, 3))
    result = gate.grow(strategy, p, o, state, 1100)
    removed = gate.prune(strategy, p, o, state, 1100)
    assert gate.proof['native_operation_identity'] and gate.proof['forced_rollback_exact']
    assert gate.pending is None and gate.events[0]['accepted'] == accepted
    if accepted:
        assert result == (1, 1) and removed == 1 and len(p['means']) == 5
    else:
        assert result == (0, 0) and removed == 0 and refinement_digest(p, o, state) == before
    with pytest.raises(RuntimeError, match='Missing joint'):
        gate.prune(strategy, p, o, state, 1100)
