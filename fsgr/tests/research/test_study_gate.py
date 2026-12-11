"""The study must not expand based on missing results or best test scores."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_missing_summary_does_not_submit_replication(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["advance", str(tmp_path)])
    def forbidden(*args, **kwargs):
        raise AssertionError("No Slurm call allowed")
    monkeypatch.setattr(subprocess, "run", forbidden)
    runpy.run_path(str(SCRIPTS / "advance_bounded_study.py"), run_name="__main__")
    assert "No replication jobs submitted" in (tmp_path / "REPLICATION_STATUS.md").read_text()


def test_winner_uses_validation_not_test(tmp_path, monkeypatch):
    names=["dense_photo", "dense_guided", "random_sparse"]
    (tmp_path / "spec.json").write_text(json.dumps({"variants": {n: {} for n in names}}))
    (tmp_path / "submission.json").write_text(json.dumps({"jobs": {"audit": "123"}}))
    for name,val,test in [("audit",.1,.1),("dense_photo",.095,.095),
                          ("dense_guided",.09,.2),("random_sparse",.092,.08)]:
        p=tmp_path/name;p.mkdir()
        for split,score in [("val",val),("test",test)]:
            (p/(split+'.json')).write_text(json.dumps({"aggregate":{"dreamsim":score,"psnr":20.,"lpips":.2}}))
    monkeypatch.setattr(sys,"argv",["collect",str(tmp_path)])
    monkeypatch.setattr(subprocess,"run",lambda *a,**k:SimpleNamespace(stdout="accounting"))
    runpy.run_path(str(SCRIPTS/'collect_bounded_pilot.py'),run_name="__main__")
    decision=json.loads((tmp_path/'decision.json').read_text())
    assert decision['best_on_validation']['variant']=='dense_guided'
    assert decision['go_to_replication']


def test_failed_dreamsim_scoring_does_not_submit_replication(tmp_path, monkeypatch):
    (tmp_path/'spec.json').write_text(json.dumps({'variants':{'dense_photo':{},'dense_guided':{}}}))
    (tmp_path/'decision.json').write_text(json.dumps({'go_to_replication':True}))
    for name in ['audit','dense_photo','dense_guided']:
        (tmp_path/name).mkdir()
        for split in ['val','test']:
            aggregate={} if name=='dense_guided' and split=='test' else {'dreamsim':.1}
            (tmp_path/name/(split+'.json')).write_text(json.dumps({'aggregate':aggregate}))
    monkeypatch.setattr(sys,'argv',['advance',str(tmp_path)])
    def forbidden(*args,**kwargs):raise AssertionError('No Slurm call allowed')
    monkeypatch.setattr(subprocess,'run',forbidden)
    runpy.run_path(str(SCRIPTS/'advance_bounded_study.py'),run_name='__main__')
    assert 'missing/nonfinite DreamSim' in (tmp_path/'REPLICATION_STATUS.md').read_text()


def test_spatial_capacity_savings_cannot_hide_stronger_global_control(tmp_path, monkeypatch):
    scores={'audit':.1,'dense_photo':.095,'global_photo':.093,'coarse_photo':.099,
            'uniform_photo':.096,'random_refined_photo':.099,'adaptive_photo':.094}
    variants={n:{} for n in scores if n!='audit'}
    (tmp_path/'spec.json').write_text(json.dumps({'variants':variants,'study':'spatial_haar'}))
    (tmp_path/'submission.json').write_text(json.dumps({'jobs':{'audit':'123'}}))
    for name,score in scores.items():
        path=tmp_path/name;path.mkdir()
        for split in ['val','test']:
            (path/(split+'.json')).write_text(json.dumps({'aggregate':{'dreamsim':score,'psnr':20.,'lpips':.2}}))
        (path/'training.json').write_text(json.dumps({'trainable_parameters':36_000_000 if name=='dense_photo' else 9000,
                                                     'seconds':1,'peak_cuda_bytes':1}))
    monkeypatch.setattr(sys,'argv',['collect',str(tmp_path)])
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:SimpleNamespace(stdout='accounting'))
    runpy.run_path(str(SCRIPTS/'collect_bounded_pilot.py'),run_name='__main__')
    decision=json.loads((tmp_path/'decision.json').read_text())
    assert decision['checks']['reduces_trainable_parameters_100x']
    assert not decision['checks']['beats_global_1pct']
    assert not decision['go_to_replication']


def test_footprint_mean_improvement_cannot_hide_a_large_view_regression(tmp_path, monkeypatch):
    names=['audit','dense_photo','full_native_reference','anchored_reference','resumed_8',
           'native_restart_8','footprint_2','footprint_4','footprint_8']
    (tmp_path/'spec.json').write_text(json.dumps({'study':'footprint','variants':{name:{} for name in names if name!='audit'}}))
    (tmp_path/'submission.json').write_text(json.dumps({'jobs':{'audit':'123'}}))
    for name in names:
        path=tmp_path/name;path.mkdir()
        values=[.1]*5 if name=='audit' else [.095]*5
        if name=='footprint_2':values=[.12]+[.08875]*4
        if name=='footprint_4':values=[.0952]*5
        payload={'aggregate':{'dreamsim':sum(values)/5,'psnr':20.,'lpips':.2},
                 'per_image':[{'image_stem':str(i),'dreamsim':value} for i,value in enumerate(values)]}
        for split in ['val','test']:(path/(split+'.json')).write_text(json.dumps(payload))
        parameters={'footprint_2':200,'footprint_4':400}.get(name,800)
        (path/'training.json').write_text(json.dumps({'trainable_parameters':parameters,'seconds':1.,'peak_cuda_bytes':1}))
    monkeypatch.setattr(sys,'argv',['collect',str(tmp_path)])
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:SimpleNamespace(stdout='accounting'))
    runpy.run_path(str(SCRIPTS/'collect_bounded_pilot.py'),run_name='__main__')
    decision=json.loads((tmp_path/'decision.json').read_text())
    assert not decision['checks']['footprint_2']['no_large_per_view_regression']
    assert decision['selected_candidate']['variant']=='footprint_4'
    assert not decision['go_to_replication']
