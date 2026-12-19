"""CPU fake-model tests: no renderer, training, restored state, or GPU."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import probe
import route_adapter


class Model:
    def __init__(self):
        self.param = torch.nn.Parameter(torch.tensor([1.]))
        self.param.grad = torch.tensor([0.5])
        self.info = {'means2d': torch.tensor([[1., 2.]]), 'radii': torch.tensor([1.])}
        self.info['means2d'].absgrad = torch.tensor([[3., 4.]])
        self.strategy = SimpleNamespace(step_post_backward=lambda **kwargs: None)
    def named_parameters(self): return [('p', self.param)]


class ObserverTests(unittest.TestCase):
    def test_observes_different_capture_and_adc(self):
        model = Model()
        optim = SimpleNamespace(optimizer_scaler_step_some=lambda *args, **kwargs: None)
        trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model), optimizers=optim)
        state = SimpleNamespace(component_digests=lambda _: {'rng': 'same'}, state_digest=lambda t: str(t))
        def fake_capture(loss, projected, scale):
            return torch.tensor([[float(loss), 0.]]), torch.tensor([[float(loss), 1.]])
        with patch.object(route_adapter, 'capture', fake_capture):
            with probe._observe(trainer, state, 1001) as observed:
                route_adapter.capture(1, model.info['means2d'], 1)
                route_adapter.capture(2, model.info['means2d'], 1)
                optim.optimizer_scaler_step_some()
                model.strategy.step_post_backward(step=1001, info=model.info)
            self.assertEqual(len(observed[0]), 2)
            self.assertTrue(torch.equal(observed[1]['p'], torch.tensor([0.5])))
            self.assertTrue(torch.equal(observed[2]['absolute'], torch.tensor([[3., 4.]])))
            self.assertIs(route_adapter.capture, fake_capture)

    def test_mutation_during_capture_fails(self):
        model = Model()
        trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model),
            optimizers=SimpleNamespace(optimizer_scaler_step_some=lambda: None))
        count = [0]
        def digest(_):
            count[0] += 1
            return {'counter': count[0]}
        state = SimpleNamespace(component_digests=digest, state_digest=lambda t: str(t))
        with patch.object(route_adapter, 'capture', lambda *a: (torch.ones(1), torch.ones(1))):
            with self.assertRaisesRegex(RuntimeError, 'changed protected trainer state'):
                with probe._observe(trainer, state, 1001):
                    route_adapter.capture(1, model.info['means2d'], 1)


if __name__ == '__main__': unittest.main()
