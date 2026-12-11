"""Finite, validation-gated replication; does not submit a blind search."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parent=Path(sys.argv[1]).resolve();decision_path=parent/'decision.json'
    if not decision_path.exists():
        (parent/'REPLICATION_STATUS.md').write_text('Pilot summary is missing. No replication jobs submitted. Inspect failed jobs first.\n')
        return
    decision=json.loads(decision_path.read_text())
    original=json.loads((parent/'spec.json').read_text())
    missing=[str(parent/name/(split+'.json')) for name in ['audit']+list(original['variants'])
             for split in ['val','test'] if not (parent/name/(split+'.json')).exists()]
    if missing:
        (parent/'REPLICATION_STATUS.md').write_text(
            '# Incomplete pilot\n\nNo replication submitted: required branch metrics are missing.\n\n'+
            '\n'.join(missing)+'\n')
        return
    invalid=[]
    for name in ['audit']+list(original['variants']):
        for split in ['val','test']:
            try:
                score=json.loads((parent/name/(split+'.json')).read_text())['aggregate']['dreamsim']
                if not isinstance(score,(int,float)) or not math.isfinite(score):raise ValueError('Invalid metric')
            except (KeyError,ValueError,TypeError):invalid.append(name+'/'+split)
    if invalid:
        (parent/'REPLICATION_STATUS.md').write_text('No replication submitted: missing/nonfinite DreamSim in '+', '.join(invalid)+'\n')
        return
    if not decision['go_to_replication']:
        (parent/'REPLICATION_STATUS.md').write_text(
            '# Replication gate closed\n\nThe pilot did not meet its prespecified validation criterion. '
            'No larger benchmark was submitted. This does not establish a positive method result. '
            'See RESULTS.md and decision.json; retain every branch for diagnosis.\n')
        return
    winner=decision.get('selected_candidate',decision['best_on_validation'])['variant']
    root=Path(__file__).resolve().parents[2] if 'github' in str(Path(__file__).resolve()) else Path('/home/qzf7nj/nerf/github/jhapl-nerf')
    launcher=root/'fsgr/scripts/submit_bounded_pilot.py'
    records=[]
    # Two additional adaptation seeds on t02, and three on the independent t04 scene.
    # Base geometry is shared within each scene: these are adaptation replicates,
    # not claims of independently retrained base reconstructions.
    for scene,seed in [('t02',17),('t02',43),('t04',42),('t04',17),('t04',43)]:
        child=parent.parent/(parent.name+'_'+scene+'_seed'+str(seed))
        if not (child/'spec.json').exists():
            child.mkdir(parents=True,exist_ok=True)
            shutil.copytree(parent/'source',child/'source',ignore=shutil.ignore_patterns('__pycache__'))
            spec=copy.deepcopy(original);spec['run_dir']=str(child);spec['seed']=seed
            names={'dense_photo',winner}
            if winner=='utility_sparse':names.update(['random_sparse','utility_sparse_photo'])
            if original.get('study')=='spatial_haar':names=set(original['variants'])
            spec['variants']={k:v for k,v in original['variants'].items() if k in names}
            if scene=='t04':
                pack=Path('/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl')
                configs=list((pack/'gs_t04_nested_tit').rglob('config.yml'))
                if len(configs)!=1:raise RuntimeError('Need exactly one t04 base config')
                spec['pack']=str(pack);spec['config']=str(configs[0]);spec['cache']=str(pack/'fsgr_cache')
                spec['checkpoint']=str(configs[0].parent/'nerfstudio_models/step-000029999.ckpt')
                assert Path(spec['checkpoint']).exists()
            spec['pilot_parent']=str(parent);spec['selected_on_parent_validation']=winner
            (child/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
        response=subprocess.run([sys.executable,str(launcher),'--run-dir',str(child)],capture_output=True,text=True)
        records.append({'scene':scene,'adaptation_seed':seed,'run':str(child),'returncode':response.returncode,
                        'stdout':response.stdout,'stderr':response.stderr})
        (parent/'replication_submissions.json').write_text(json.dumps(records,indent=2)+'\n')
        if response.returncode:raise RuntimeError(response.stderr)
    (parent/'REPLICATION_STATUS.md').write_text('# Validation gate passed\n\nSubmitted five finite replication runs: '
        'two further t02 adaptation seeds and three t04 seeds. The method was selected using parent validation only. '
        'The same source/configuration is used without test-driven hyperparameter changes. '
        'This is replication in two WRIVA scenes, not a general state-of-the-art claim. '
        'See replication_submissions.json and each child RESULTS.md.\n')


if __name__=='__main__':main()
