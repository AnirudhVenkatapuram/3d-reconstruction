"""Prevent cross-capture/seed native controls from entering a confirmation."""
import importlib.util
import json
from pathlib import Path

import pytest


path=Path(__file__).resolve().parents[1]/'scripts/submit_depth_controls.py'
spec=importlib.util.spec_from_file_location('depth_submission',path)
submission=importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)


def make_reference(root,name,seed):
    cell=root/'native'
    config=cell/'training/experiment/splatfacto/fixed/config.yml'
    config.parent.mkdir(parents=True)
    (cell/'initialization.json').write_text(json.dumps({'seed':seed}))
    directory=root/name
    directory.mkdir()
    (directory/'spec.json').write_text(json.dumps({'config':str(config)}))
    return directory


def test_seed43_confirmation_uses_retrained_reference(tmp_path):
    directory=make_reference(tmp_path,'20261027_wriva_rank_t02_seed43_heldout_recovery_v1',43)
    actual,_,_=submission.reference_run(tmp_path,'heldout','t02',43)
    assert actual==directory


def test_reference_with_wrong_initial_seed_is_rejected(tmp_path):
    make_reference(tmp_path,'20261027_wriva_rank_t02_seed43_heldout_recovery_v1',42)
    with pytest.raises(RuntimeError,match='initial training seed'):
        submission.reference_run(tmp_path,'heldout','t02',43)


def test_cross_capture_native_reuse_is_rejected_before_creating_run(tmp_path):
    with pytest.raises(ValueError,match='cannot be reused'):
        submission.submit(tmp_path,'heldout',reuse_native=True,capture='t04')


def test_confirmation_cannot_change_frozen_weight(tmp_path):
    make_reference(tmp_path,'20261027_wriva_rank_t04_heldout_v1',42)
    decision=tmp_path/'decision.json'
    decision.write_text(json.dumps(dict(confidence_policy='quantile',depth_arms=['depth_001'])))
    with pytest.raises(ValueError,match='frozen discovery decision'):
        submission.submit(tmp_path,'heldout',capture='t04',depth_arms=['depth_01'],decision=decision)
