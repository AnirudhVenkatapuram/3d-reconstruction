import pytest
import torch

from fsgr.research.depth_rendering import geometric_inputs


@pytest.mark.parametrize('mode,frozen',[('separate_all',False),('separate_shape_frozen',True)])
def test_shape_freezing_keeps_depth_values_and_position_opacity_gradients(mode,frozen):
    parameters={key:torch.nn.Parameter(torch.full((4,width),.2))
        for key,width in [('means',3),('quats',4),('scales',3),('opacities',1)]}
    inputs=geometric_inputs(parameters,mode)
    reference=geometric_inputs(parameters,'separate_all')
    assert all(torch.equal(inputs[key],reference[key]) for key in inputs)
    objective=sum(value.square().sum() for value in inputs.values())
    gradients=torch.autograd.grad(objective,list(parameters.values()),allow_unused=True)
    by_name=dict(zip(parameters,gradients))
    assert by_name['means'].abs().sum()>0 and by_name['opacities'].abs().sum()>0
    assert (by_name['scales'] is None)==frozen
    assert (by_name['quats'] is None)==frozen
    # Routing depth gradients must not freeze the actual model parameters for RGB.
    sum(value.square().sum() for value in parameters.values()).backward()
    assert all(value.grad is not None and value.grad.abs().sum()>0 for value in parameters.values())


def test_unknown_depth_gradient_route_is_rejected():
    with pytest.raises(ValueError,match='declared separate'):
        geometric_inputs({},'mystery')
