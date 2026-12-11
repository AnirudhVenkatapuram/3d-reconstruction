import torch
from fsgr.research.spatial import SpatialAppearanceBank, haar_children


def points_in_two_parents():
    bits=torch.tensor([[i%2, (i//2)%2, (i//4)%2] for i in range(8)])
    first=(.25+.5*bits)/2
    second=first+torch.tensor([.5, 0., 0.])
    return torch.cat([first,second]).float()


def test_child_basis_is_orthonormal_and_excludes_constant():
    basis=haar_children()
    torch.testing.assert_close(basis.T@basis,torch.eye(7),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(basis.sum(0),torch.zeros(7),atol=1e-6,rtol=1e-6)


def test_refinement_targets_opposing_child_updates_and_matches_random_budget():
    means=points_in_two_parents()
    gradients=torch.ones_like(means)
    gradients[:8]*=torch.tensor([1.,-1.]*4)[:,None]
    kwargs=dict(resolution=2,refinements=1,photo_gradients=gradients,
                bounds=torch.tensor([[0.,0.,0.],[1.,1.,1.]]))
    utility=SpatialAppearanceBank(means,**kwargs)
    random=SpatialAppearanceBank(means,mode="random",**kwargs)
    assert utility.selected_cells.tolist()==[0]
    assert utility.coefficients.numel()==random.coefficients.numel()==(8+7)*12
    assert all(int(x) in [0,1] for x in random.selected_cells)


def test_export_rebuilds_mapping_and_preserves_shared_gradient_and_bound():
    means=points_in_two_parents()
    bank=SpatialAppearanceBank(means,resolution=2,refinements=1,mode="random",
        bounds=torch.tensor([[0.,0.,0.],[1.,1.,1.]]))
    with torch.no_grad():bank.coefficients.normal_()
    restored=SpatialAppearanceBank.from_export(means,bank.export())
    torch.testing.assert_close(bank.effective_coefficients(),restored.effective_coefficients())
    coefficients=restored.effective_coefficients()
    restored.bounded(coefficients).sum().backward()
    assert restored.coefficients.grad is not None and restored.coefficients.grad.norm()>0
    assert restored.bounded(1000*coefficients).abs().max()<=restored.epsilon
    assert 'cell_ids' not in bank.export()


def test_global_broadcast_matches_gather_values_and_gradients():
    bank=SpatialAppearanceBank(points_in_two_parents(),resolution=1)
    with torch.no_grad():bank.coefficients.normal_()
    probe=torch.randn(len(bank.cell_ids),4,3)
    broadcast=bank.effective_coefficients()
    gathered=bank.coefficients[bank.cell_ids]
    torch.testing.assert_close(broadcast,gathered)
    actual=torch.autograd.grad((broadcast*probe).sum(),bank.coefficients)[0]
    expected=torch.autograd.grad((gathered*probe).sum(),bank.coefficients)[0]
    torch.testing.assert_close(actual,expected)
