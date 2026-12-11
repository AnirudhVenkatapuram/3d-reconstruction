"""Small CPU-only synthetic check; not a gsplat or training validation."""
from collections import defaultdict
from types import SimpleNamespace
import torch
from route_adapter import CandidateRouteAdapter, capture
from route_contract import choose_route


class FakeRaster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected):
        ctx.save_for_backward(projected)
        return projected.clone()

    @staticmethod
    def backward(ctx, gradient):
        projected, = ctx.saved_tensors
        projected.absgrad = gradient.abs().clone()
        return gradient


class Model:
    def __init__(self):
        self.strategy = SimpleNamespace(absgrad=True, key_for_gradient='means2d')
        self.config = SimpleNamespace(enable_perceptual_loss=True, beta=1e-5)
        self.step = 1
        self.seen = None

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        return {'main_loss': 3 * outputs['pixel'].sum(),
                'perceptual_vggt': 5 * outputs['pixel'].sum()}

    def step_post_backward(self, step):
        self.seen = self.info['means2d'].absgrad.clone()


def setup(arm):
    model = Model()
    cb = SimpleNamespace(func=model.step_post_backward, where_to_run=['after'],
                         args=[], kwargs={}, iters=None, update_every_num_iters=1)
    trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model), callbacks=[cb],
                              optimizers=SimpleNamespace(parameters={'means': object()}),
                              gradient_accumulation_steps=defaultdict(lambda: 1),
                              grad_scaler=SimpleNamespace(get_scale=lambda: 1.0))
    adapter = CandidateRouteAdapter(trainer, arm, 'after').install()
    parameter = torch.tensor([[1.0, 1.0]], requires_grad=True)
    projected = parameter * 1
    projected.retain_grad()
    model.info = {'means2d': projected, 'radii': torch.ones(1)}
    losses = model.get_loss_dict({'pixel': FakeRaster.apply(projected)}, {})
    sum(losses.values()).backward()
    return model, cb, adapter, parameter, projected


def main():
    photo_signed, combined_signed = torch.tensor([3., 4.]), torch.tensor([6., 8.])
    photo_abs, combined_abs = torch.tensor([5., 2.]), torch.tensor([8., 9.])
    for arm in ('C00', 'C10', 'C01', 'C11', 'CS'):
        result = choose_route(arm, photo_signed, combined_signed, photo_abs, combined_abs)
        expected = photo_abs * 2 if arm == 'CS' else photo_abs if arm in ('C00', 'C10') else combined_abs
        assert torch.equal(result.adc_absgrad, expected)
        assert result.apply_feature_to_parameters == (arm in ('C10', 'C11', 'CS'))
        assert result.adc_absgrad.data_ptr() != expected.data_ptr()
        model, cb, adapter, parameter, _ = setup(arm)
        cb.func(step=1)
        assert torch.all(parameter.grad == (8 if arm in ('C10', 'C11', 'CS') else 3))
        assert torch.all(model.seen == (3 if arm in ('C00', 'C10') else 8))
        adapter.uninstall()
    assert choose_route('CS', photo_signed * 0, combined_signed * 0, photo_abs, combined_abs).magnitude_ratio == 1
    masked = choose_route('CS', torch.tensor([[3., 4.], [100., 0.]]),
                          torch.tensor([[6., 8.], [1., 0.]]),
                          torch.ones(2, 2), torch.ones(2, 2),
                          visible_mask=torch.tensor([True, False]))
    assert masked.magnitude_ratio == 2
    for args in [('CS', photo_signed * 0, combined_signed, photo_abs, combined_abs),
                 ('C11', photo_signed, combined_signed, photo_abs, combined_abs * float('nan'))]:
        try:
            choose_route(*args)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid statistic accepted')
    projected = torch.ones(1, 2, requires_grad=True) * 1
    projected.retain_grad()
    try:
        capture(FakeRaster.apply(projected).sum() + float('inf'), projected, 1.0)
    except ValueError as error:
        assert 'finite differentiable scalar' in str(error)
    else:
        raise AssertionError('nonfinite loss accepted')
    _, cb, _, _, projected = setup('C11')
    projected.absgrad = projected.absgrad + 1
    try:
        cb.func(step=1)
    except RuntimeError as error:
        assert 'ordinary backward differs' in str(error)
    else:
        raise AssertionError('mismatched ordinary backward accepted')
    model = Model()
    model.get_loss_dict = lambda outputs, batch, metrics_dict=None: {
        'main_loss': outputs['pixel'].sum(), 'perceptual_vggt': torch.zeros(())}
    cb = SimpleNamespace(func=model.step_post_backward, where_to_run=['after'],
                         args=[], kwargs={}, iters=None, update_every_num_iters=1)
    trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model), callbacks=[cb],
                              optimizers=SimpleNamespace(parameters={'means': object()}),
                              gradient_accumulation_steps=defaultdict(lambda: 1),
                              grad_scaler=SimpleNamespace(get_scale=lambda: 1.0))
    CandidateRouteAdapter(trainer, 'C11', 'after').install()
    try:
        model.get_loss_dict({'pixel': torch.ones(1, requires_grad=True)}, {})
    except RuntimeError as error:
        assert 'invalid live feature loss' in str(error)
    else:
        raise AssertionError('silent zero feature fallback accepted')
    print('PASS: five synthetic routes, guards, callback and backward mismatch refusal; CPU only')


if __name__ == '__main__':
    main()
