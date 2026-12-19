"""Resume regression: omitted native camera/ADC state changes the next update."""
import copy
import random
from types import SimpleNamespace

import numpy as np
import torch

from fsgr.research.paired_state import capture_sidecar, restore_sidecar, restore_rng, state_digest


def test_sidecar_restores_adc_camera_sampling_and_all_rng(monkeypatch):
    fake_cuda=[torch.tensor([1,2,3],dtype=torch.uint8)]
    monkeypatch.setattr(torch.cuda,'get_rng_state_all',lambda:copy.deepcopy(fake_cuda))
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',lambda values:fake_cuda.__setitem__(slice(None),copy.deepcopy(values)))
    model=SimpleNamespace(step=1000,strategy_state={'grad2d':torch.tensor([.1,.2]),'count':torch.tensor([4.,7.])})
    dm=SimpleNamespace(train_unseen_cameras=[4,1,2],eval_unseen_cameras=[2,0],
        random_generator=random.Random(42),train_cameras={'poses':torch.eye(4)})
    trainer=SimpleNamespace(step=1000,pipeline=SimpleNamespace(model=model,datamanager=dm))
    sidecar=capture_sidecar(trainer)
    expected=(random.random(),np.random.rand(),torch.rand(3),dm.random_generator.random())
    model.strategy_state['count'].zero_();dm.train_unseen_cameras.pop(0)
    dm.train_cameras['poses'].zero_();model.step=30000;trainer.step=1200
    fake_cuda[0].zero_()
    restore_sidecar(trainer,sidecar);restore_rng(sidecar['rng'])
    actual=(random.random(),np.random.rand(),torch.rand(3),dm.random_generator.random())
    assert actual[:2]==expected[:2] and torch.equal(actual[2],expected[2]) and actual[3]==expected[3]
    assert trainer._start_step==1001 and model.step==trainer.step==1000
    assert dm.train_unseen_cameras[0]==4
    assert torch.equal(model.strategy_state['count'],torch.tensor([4.,7.]))
    assert torch.equal(dm.train_cameras['poses'],torch.eye(4))
    assert fake_cuda[0].tolist()==[1,2,3]


def test_digest_detects_sampler_and_adam_changes():
    baseline={'queue':[3,2,1],'moment':torch.tensor([[1.,2.]]),'counter':1000}
    assert state_digest(baseline)==state_digest(copy.deepcopy(baseline))
    wrong_queue=copy.deepcopy(baseline);wrong_queue['queue'].reverse()
    wrong_moment=copy.deepcopy(baseline);wrong_moment['moment'][0,0]+=1
    assert state_digest(baseline)!=state_digest(wrong_queue)
    assert state_digest(baseline)!=state_digest(wrong_moment)
