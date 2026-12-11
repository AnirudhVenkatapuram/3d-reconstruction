"""CPU mock integration of fit-only teacher guard plus candidate routes."""
from collections import defaultdict
from types import SimpleNamespace
import torch
from check_synthetic import FakeRaster
from check_teacher_guard import Model as TeacherModel, rng, restore, digest
from route_adapter import CandidateRouteAdapter
from teacher_data_guard import install_teacher_data_guard


class Model(TeacherModel):
    def __init__(self):
        super().__init__()
        self.strategy = SimpleNamespace(absgrad=True, key_for_gradient='means2d')
        self.step = 1
        self.seen = None

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        losses['main_loss'] = ((outputs['rgb'] - batch['image']) ** 2).mean()
        return losses

    def step_post_backward(self, step):
        self.seen = self.info['means2d'].absgrad.clone()


def run(arm):
    model = Model()
    cb = SimpleNamespace(func=model.step_post_backward, where_to_run=['after'],
                         args=[], kwargs={}, iters=None, update_every_num_iters=1)
    dm = SimpleNamespace(train_dataset=SimpleNamespace(image_filenames=['/training/a.png']))
    trainer = SimpleNamespace(pipeline=SimpleNamespace(model=model, datamanager=dm), callbacks=[cb],
                              optimizers=SimpleNamespace(parameters={'means': object()}),
                              gradient_accumulation_steps=defaultdict(lambda: 1),
                              grad_scaler=SimpleNamespace(get_scale=lambda: 1.0))
    sources = dict(train_stems=['a'], teacher_checkpoint='teacher', feature_cache_dir='cache')
    install_teacher_data_guard(trainer, arm, sources, rng_state=rng, restore_rng=restore, state_digest=digest)
    adapter = CandidateRouteAdapter(trainer, arm, 'after').install()
    param = torch.zeros(2, 2, 2, requires_grad=True)
    projected = param * 1
    projected.retain_grad()
    model.info = {'means2d': projected, 'radii': torch.ones(2, 2)}
    base = FakeRaster.apply(projected)
    rgb = torch.cat((base, base[..., :1]), dim=-1)
    outputs = {'rgb': rgb, 'background': torch.zeros(3)}
    batch = {'image': torch.ones(2, 2, 3), 'image_idx': 0}
    before = rng()
    loss = model.get_loss_dict(outputs, batch)
    assert torch.equal(before, rng())
    sum(loss.values()).backward()
    cb.func(step=1)
    assert model._vggt is not None and not model._vggt.training
    assert all(not p.requires_grad and p.grad is None for p in model._vggt.parameters())
    adapter.uninstall()
    return param.grad.clone(), model.seen.clone()


def main():
    results = {arm: run(arm) for arm in ('C00', 'C10', 'C01', 'C11', 'CS')}
    assert torch.equal(results['C00'][0], results['C01'][0])
    assert torch.equal(results['C10'][0], results['C11'][0])
    assert torch.equal(results['C10'][0], results['CS'][0])
    assert not torch.equal(results['C00'][0], results['C10'][0])
    assert torch.equal(results['C00'][1], results['C10'][1])
    assert torch.equal(results['C01'][1], results['C11'][1])
    assert not torch.equal(results['C00'][1], results['C01'][1])
    print('PASS: composed fit-only teacher guard and five routes; mock CPU only')


if __name__ == '__main__':
    main()
