from pathlib import Path
from types import SimpleNamespace
import random
import pytest
import torch

from fsgr.research.appearance import AppearanceBank
from fsgr.research.controls import camera_indices, continuation_config, rebind_loaded_optimizer_parameters, swap_renderer_attributes, restrict_gaussian_training, restart_active_optimizers


def test_continuation_camera_order_matches_adapter_order():
    rng=random.Random(42);expected=[]
    for _ in range(3):
        values=list(range(7));rng.shuffle(values)
        while values:expected.append(values.pop())
    assert list(camera_indices(7,42,21))==expected


class Config(SimpleNamespace):
    def get_checkpoint_dir(self):
        return self.output_dir/self.experiment_name/'splatfacto'/self.timestamp/'nerfstudio_models'


def test_resume_config_uses_additional_steps_and_separate_output(tmp_path):
    original=Config(max_num_iterations=30000,output_dir=tmp_path/'base',experiment_name='original',
        timestamp='old',machine=SimpleNamespace(seed=1),viewer=SimpleNamespace(quit_on_train_completion=False))
    checkpoint=tmp_path/'source/step-000029999.ckpt'
    configured=continuation_config(original,{'steps':600,'seed':42,'checkpoint':str(checkpoint)},tmp_path/'control')
    assert configured.max_num_iterations==600
    assert configured.load_dir==checkpoint.parent and configured.load_step==29999
    assert configured.load_scheduler
    assert configured.get_checkpoint_dir().is_relative_to(tmp_path/'control')
    assert original.max_num_iterations==30000 and original.machine.seed==1


def test_rebinding_preserves_adam_state_and_updates_replaced_parameters():
    previous=torch.nn.Parameter(torch.ones(3))
    optimizer=torch.optim.Adam([previous],lr=.01)
    previous.sum().backward();optimizer.step();optimizer.zero_grad()
    state=optimizer.state[previous];step=state['step'].clone();moment=state['exp_avg'].clone()
    current=torch.nn.Parameter(previous.detach().clone())
    holder=SimpleNamespace(optimizers={'features_dc':optimizer},parameters={'features_dc':[previous]})
    trainer=SimpleNamespace(optimizers=holder,
        pipeline=SimpleNamespace(get_param_groups=lambda:{'features_dc':[current]}))
    assert optimizer.param_groups[0]['params'][0] is not current
    assert rebind_loaded_optimizer_parameters(trainer)==['features_dc']
    assert optimizer.param_groups[0]['params'][0] is current
    assert optimizer.state[current] is state
    torch.testing.assert_close(state['step'],step)
    torch.testing.assert_close(state['exp_avg'],moment)
    before=current.detach().clone();old=previous.detach().clone()
    current.sum().backward();optimizer.step()
    assert not torch.equal(current,before)
    torch.testing.assert_close(previous,old)


def test_rebinding_rejects_incompatible_loaded_moments():
    previous=torch.nn.Parameter(torch.ones(3));optimizer=torch.optim.Adam([previous])
    previous.sum().backward();optimizer.step()
    current=torch.nn.Parameter(torch.ones(5))
    trainer=SimpleNamespace(optimizers=SimpleNamespace(optimizers={'x':optimizer},parameters={}),
        pipeline=SimpleNamespace(get_param_groups=lambda:{'x':[current]}))
    with pytest.raises(RuntimeError,match='Adam state'):
        rebind_loaded_optimizer_parameters(trainer)


def test_dc_capacity_and_linear_bound_control_have_matched_initial_derivatives():
    dc=AppearanceBank(torch.arange(5),degree=0)
    assert dc.coefficients.numel()==15 and dc.export()['degree']==0
    bounded=AppearanceBank(torch.arange(5));linear=AppearanceBank(torch.arange(5),enforce_bound=False)
    value=torch.zeros(5,3,requires_grad=True)
    a=torch.autograd.grad(bounded.bounded(value).sum(),value)[0]
    b=torch.autograd.grad(linear.bounded(value).sum(),value)[0]
    torch.testing.assert_close(a,b)
    assert linear.bounded(torch.full((5,3),3.)).max()>linear.epsilon
    assert bounded.bounded(torch.full((5,3),3.)).max()<bounded.epsilon


def test_attribute_intervention_changes_only_selected_attributes_without_aliasing():
    base=torch.nn.Module()
    for key,tensor in {'means':torch.zeros(2,3),'quats':torch.ones(2,4),'scales':torch.ones(2,3),
                       'opacities':torch.full((2,),.5),'sh':torch.zeros(2,16,3)}.items():
        base.register_buffer(key,tensor)
    state={'means':torch.ones(2,3),'quats':torch.full((2,4),2.),'scales':torch.zeros(2,3),
           'opacities':torch.full((2,1),2.),'features_dc':torch.ones(2,3),'features_rest':torch.ones(2,15,3)}
    edited=swap_renderer_attributes(base,state,['opacity'])
    torch.testing.assert_close(edited.opacities,torch.full((2,),2.).sigmoid())
    for name in ['means','quats','scales','sh']:
        torch.testing.assert_close(getattr(edited,name),getattr(base,name))
    edited.means.fill_(4.)
    torch.testing.assert_close(base.means,torch.zeros(2,3))
    with pytest.raises(ValueError,match='topology'):
        swap_renderer_attributes(base,{**state,'means':torch.zeros(3,3)},['centers'])


@pytest.mark.parametrize('groups,active_names', [
    (['opacity','shape'], ['opacities','quats','scales']),
    (['opacity','axis_scales'], ['opacities','scales']),
    (['dc_color','opacity','axis_scales'], ['features_dc','opacities','scales']),
    (['dc_color','opacity','shape'], ['features_dc','opacities','quats','scales'])])
def test_retrained_attributes_freeze_values_and_loaded_adam_counters(groups,active_names):
    parameters=torch.nn.ParameterDict({name:torch.nn.Parameter(torch.ones(2)) for name in
        ['features_dc','features_rest','opacities','scales','quats','means']})
    optimizers={name:torch.optim.Adam([p],lr=.01) for name,p in parameters.items()}
    sum(p.sum() for p in parameters.values()).backward()
    for opt in optimizers.values():opt.step();opt.zero_grad(set_to_none=True)
    original={name:p.detach().clone() for name,p in parameters.items()}
    model=SimpleNamespace(gauss_params=parameters,strategy=SimpleNamespace(refine_stop_iter=15000))
    with pytest.raises(ValueError,match='refinement'):
        restrict_gaussian_training(model,['opacity'],10000)
    assert restrict_gaussian_training(model,groups,30000)==active_names
    sum(p.sum() for p in parameters.values()).backward()
    for name,opt in optimizers.items():
        opt.step()
        active=name in active_names
        assert float(opt.state[parameters[name]]['step'])==(2 if active else 1)
        assert torch.equal(parameters[name],original[name]) is not active
    model.strategy.step_pre_backward()  # No projected-mean gradient is needed after refinement.


def test_explicit_adam_restart_preserves_frozen_state_and_learning_rates():
    a = torch.nn.Parameter(torch.ones(2)); b = torch.nn.Parameter(torch.ones(2))
    optimizers = {'active': torch.optim.Adam([a], lr=.005), 'frozen': torch.optim.Adam([b], lr=.02)}
    (a.sum() + b.sum()).backward()
    for optimizer in optimizers.values():
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
    frozen_state = optimizers['frozen'].state[b]
    restart_active_optimizers(SimpleNamespace(optimizers=optimizers), ['active'])
    assert not optimizers['active'].state
    assert optimizers['frozen'].state[b] is frozen_state
    a.sum().backward(); optimizers['active'].step()
    assert float(optimizers['active'].state[a]['step']) == 1
    assert float(frozen_state['step']) == 1
    assert optimizers['active'].param_groups[0]['lr'] == .005
