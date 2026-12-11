import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace


def test_reused_completed_results_do_not_depend_on_expired_slurm_ids(tmp_path,monkeypatch):
    source=tmp_path/'source';source.mkdir()
    (source/'dummy').write_bytes(b'pinned')
    (tmp_path/'spec.json').write_text(json.dumps({'variants':{'dense_photo':{},'global_photo':{}},
        'study':'spatial_haar','source_sha256':{'dummy':hashlib.sha256(b'pinned').hexdigest()}}))
    (tmp_path/'submission.json').write_text(json.dumps({'jobs':{'audit':'123','dense_photo':'124'},
        'attempts':[],'reused_artifacts':{'branches':['audit','dense_photo']}}))
    for name in ['audit','dense_photo']:
        (tmp_path/name).mkdir()
        for split in ['val','test']:
            (tmp_path/name/(split+'.json')).write_text(json.dumps({'aggregate':{'dreamsim':.1}}))
    (tmp_path/'audit/allocation.pt').write_bytes(b'calibration')
    calls=[]
    def submit(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0,stdout=str(9000+len(calls)),stderr='')
    monkeypatch.setattr(subprocess,'run',submit)
    monkeypatch.setattr(sys,'argv',['submit','--run-dir',str(tmp_path)])
    script=Path(__file__).resolve().parents[2]/'scripts/submit_bounded_pilot.py'
    runpy.run_path(str(script),run_name='__main__')
    assert len(calls)==2
    assert not any('dependency=' in x for x in calls[0])
    assert '--dependency=afterany:9001' in calls[1]
    assert not any('afterok:123' in x or 'afterany:123' in x for c in calls for x in c)
