import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from fsgr.research.topology_replay import TopologyTape,native_shadow


def grow(*,params,optimizers,state,mask):
    # Randomized child offsets verify that RNG, not only cardinality, is preserved.
    children=params['means'][mask]+torch.rand((int(mask.sum()),1))
    params['means']=torch.cat([params['means'],children])


def record(tmp_path):
    torch.manual_seed(83);rng=torch.get_rng_state().clone()
    p={'means':torch.arange(4.).reshape(-1,1)}
    t=TopologyTape(tmp_path/'record');t.begin(1100,'grow',4)
    t.operation('duplicate',grow,params=p,optimizers={},state={},mask=torch.tensor([True,False,True,False]))
    t.end((2,0),len(p['means']));t.finish()
    return rng,p


def test_replay_prescribes_selection_and_random_offsets(tmp_path):
    rng,reference=record(tmp_path);torch.set_rng_state(rng)
    p={'means':torch.arange(4.).reshape(-1,1)};t=TopologyTape(tmp_path/'replay',tmp_path/'record')
    t.begin(1100,'grow',4)
    t.operation('duplicate',grow,params=p,optimizers={},state={},mask=torch.tensor([False,True,False,True]))
    t.end((2,0),len(p['means']));t.finish()
    assert torch.equal(p['means'],reference['means'])


def test_rng_mismatch_stops_before_mutation(tmp_path):
    rng,_=record(tmp_path);torch.set_rng_state(rng);torch.rand(1)
    p={'means':torch.arange(4.).reshape(-1,1)};t=TopologyTape(tmp_path/'replay',tmp_path/'record');t.begin(1100,'grow',4)
    with pytest.raises(RuntimeError,match='RNG'):
        t.operation('duplicate',grow,params=p,optimizers={},state={},mask=torch.ones(4,dtype=torch.bool))
    assert len(p['means'])==4


def test_wrong_population_or_missing_phase_is_rejected(tmp_path):
    record(tmp_path);t=TopologyTape(tmp_path/'replay',tmp_path/'record')
    with pytest.raises(RuntimeError,match='population'):t.begin(1100,'grow',5)
    t=TopologyTape(tmp_path/'replay2',tmp_path/'record')
    with pytest.raises(RuntimeError,match='Missing replay phases'):t.finish()


def test_modified_mask_file_is_rejected(tmp_path):
    record(tmp_path);np.save(tmp_path/'record/mask_00000.npy',np.zeros(1,dtype=np.uint8))
    with pytest.raises(RuntimeError,match='mask changed'):TopologyTape(tmp_path/'replay',tmp_path/'record')


def test_shadow_keeps_mandatory_screen_splits_and_pruning():
    class Strategy:
        grow_grad2d=.5;grow_scale3d=.1;refine_scale2d_stop_iter=4000;grow_scale2d=.2
        prune_opa=.1;reset_every=3000;prune_scale3d=.5;prune_scale2d=.3
    p={'scales':torch.log(torch.tensor([[.01,.01,.01],[.2,.2,.2],[.01,.01,.01]])),
       'opacities':torch.tensor([[0.],[0.],[-10.]])}
    state=dict(grad2d=torch.tensor([1.,1.,0.]),count=torch.ones(3),scene_scale=1.,radii=torch.tensor([0.,0.,.4]))
    masks=native_shadow(Strategy(),p,state,3500,'grow')
    assert masks['duplicate'].tolist()==[True,False,False]
    assert masks['split'].tolist()==[False,True,True]
    assert native_shadow(Strategy(),p,state,4500,'grow')['split'].tolist()==[False,True,False]
    assert native_shadow(Strategy(),p,state,3500,'prune')['remove'].tolist()==[False,False,True]
