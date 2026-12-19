"""Prepare a finite paired replication; submit only pinned, predeclared branches."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1] / 'github/jhapl-nerf'
RUN = ROOT / '20261019_diffuse_replication'
ORACLE = ROOT / '20261019_diffuse_footprint_oracle'

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

def main():
    RUN.mkdir(exist_ok=False)
    (RUN/'logs').mkdir()
    shutil.copy2(__file__, RUN/'prepare.py')
    for name in ['replication_baseline.py', 'report_diffuse_replication.py']:
        shutil.copy2(ROOT/name, RUN/name)
    variants = {
        'full_native_reference': {'bank':'native_stock','fixed_background':True,'feature':False},
        'anchored_reference': {'bank':'native_stock','fixed_background':True,'feature':False,
                               'active_groups':['color','opacity','shape']},
        'native_7_warm': {'bank':'native_stock','fixed_background':True,'feature':False,
                          'active_groups':['dc_color','opacity','axis_scales']},
    }
    plan = {'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'steps':600,'seeds':[42,17,43],'scenes':['t02','t04'], 'cells':[],
        'interpretation':'Seeds vary continuation camera order, not the base training. One fixed base per scene. t02 seed42 is reused discovery evidence; t04 is an independent scene.',
        'selection':'Frozen candidate and settings. Validation only; test reporting only. Original train/eval overlaps retained.',
        'gate':'Per scene, mean candidate validation DS <=1.01 times the strongest mean reference and >=95% of its improvement over frozen base; >=80% improving validation views and no regression >5%+.001 in every seed. Report all paired differences and leave-one-view-out sensitivity. No significance claim from three seeds.',
        'cost_note':'Reduced active variables do not imply scene compression, measured speedup, or architectural novelty.',
        'variants':variants}
    # Pin historical provenance, including the array task that trained this base.
    p=subprocess.run(['sacct','-X','-j','19829002','--format=JobID,JobName%30,State,Start,NodeList%25,WorkDir%150,SubmitLine%2000','-P'],capture_output=True,text=True,check=True)
    (RUN/'t04_historical_sacct.txt').write_text(p.stdout)
    original_script=REPO/'wriva_work/scripts/sbatch_nested_budget_retrain_array.slurm'
    shutil.copy2(original_script,RUN/'historical_training_script.slurm')
    model=Path('/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl/gs_t04_nested_tit/unnamed/splatfacto/2026-09-13_143854')
    pack=model.parents[3]
    text=(model/'config.yml').read_text()
    old='      data: !!python/object/apply:pathlib.PosixPath []'
    assert text.count(old)==1
    # Preserve every saved model/training setting and its original checkpoint path.
    corrected=text.replace(old,'      data: !!python/object/apply:pathlib.PosixPath\n      - '+str(pack))
    (RUN/'t04_explicit_data_config.yml').write_text(corrected)
    write(RUN/'t04_provenance.json',{'job':'19829002_3','original_config':str(model/'config.yml'),
        'pack':str(pack),'saved_dataparser_transform':str(model/'dataparser_transforms.json'),
        'config_change':'Only dataparser.data: original relative . resolved using original Slurm array task3 and script cd to PACK100.',
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [model/'config.yml',model/'dataparser_transforms.json',pack/'transforms.json',original_script]}})
    for scene in plan['scenes']:
        for seed in plan['seeds']:
            cell=RUN/f'{scene}_seed{seed}'
            subprocess.run([sys.executable,str(REPO/'fsgr/scripts/submit_bounded_pilot.py'),'--run-dir',str(cell),'--prepare-only'],check=True)
            spec=json.loads((cell/'spec.json').read_text())
            spec.update(seed=seed,study='paired_diffuse_replication',variants=variants,
                selection_protocol=plan['selection'],expected_train_count=100 if scene=='t02' else 300,
                expected_val_count=5 if scene=='t02' else 15,expected_test_count=10 if scene=='t02' else 30)
            if scene=='t04':
                spec.update(config=str(RUN/'t04_explicit_data_config.yml'),checkpoint=str(model/'nerfstudio_models/step-000029999.ckpt'),
                    pack=str(pack),cache=str(pack/'fsgr_cache'),allocation_views=[0,59,119,179,239,299],
                    saved_dataparser_transform=str(model/'dataparser_transforms.json'))
            shutil.copy2(RUN/'replication_baseline.py',cell/'source/scripts/replication_baseline.py')
            worker=cell/'source/scripts/sbatch_bounded_pilot.slurm'
            script=worker.read_text()
            original='exec "${HOME}/.conda/envs/ns2/bin/python" -u -m fsgr.research.pilot'
            assert script.count(original)==1
            script=script.replace(original,'exec "${HOME}/.conda/envs/ns2/bin/python" -u "${RESEARCH_RUN}/source/scripts/replication_baseline.py"')
            worker.write_text(script)
            spec['source_sha256']={str(p.relative_to(cell/'source')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (cell/'source').rglob('*') if p.is_file()}
            write(cell/'spec.json',spec)
            (cell/'logs').mkdir()
            if scene=='t02':
                (cell/'audit').symlink_to(ORACLE/'audit',target_is_directory=True)
            elif seed!=42:
                (cell/'audit').symlink_to(RUN/'t04_seed42/audit',target_is_directory=True)
            reused={}
            if scene=='t02' and seed==42:
                for name in variants:
                    (cell/name).symlink_to(ORACLE/name,target_is_directory=True)
                    reused[name]=str((ORACLE/name).resolve())
            plan['cells'].append({'scene':scene,'seed':seed,'run':str(cell),'reused':reused})
    write(RUN/'protocol.json',plan)
    (RUN/'PLAN.md').write_text('# Fixed diffuse-footprint replication\n\n'+plan['interpretation']+'\n\n'+plan['selection']+'\n\n'+plan['gate']+'\n\n'+plan['cost_note']+'\n\nThree branches per scene/seed: full native59, position-fixed56 and candidate7. Original Adam moments, rates, objectives and fixed background; no additional feature teacher. At most15 new GPU training jobs plus one t04 provenance/baseline audit, each capped at10min.\n')
    state={'jobs':{},'attempts':[],'reused_t02_seed42':True}
    write(RUN/'submission.json',state)
    def submit(key,cell,stage,variant='',deps=None):
        cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=gpu-a6000,gpu-a40',
             '--constraint=a6000|a40','--gres=gpu:1','--mem=32G','--time=00:10:00',
             '--job-name=rep_'+key,f'--output={cell}/logs/%x_%j.out',f'--error={cell}/logs/%x_%j.err',
             f'--export=ALL,RESEARCH_RUN={cell},RESEARCH_STAGE={stage},RESEARCH_VARIANT={variant}']
        if deps:cmd+=['--dependency=afterok:'+deps,'--kill-on-invalid-dep=yes']
        cmd+=[str(cell/'source/scripts/sbatch_bounded_pilot.slurm')]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
        state['attempts'].append({'key':key,'command':cmd,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr})
        if p.returncode:
            write(RUN/'submission.json',state);raise RuntimeError(p.stderr)
        job=p.stdout.strip().split(';')[0];assert job.isdigit()
        state['jobs'][key]=job;write(RUN/'submission.json',state);print(key,job,flush=True)
        return job
    audit=submit('t04_baseline',RUN/'t04_seed42','audit')
    for item in plan['cells']:
        for name in variants:
            if name not in item['reused']:
                submit(f"{item['scene']}_s{item['seed']}_{name}",Path(item['run']),'pilot',name,audit if item['scene']=='t04' else None)
    # Reporting runs after all GPU attempts, including failures, and verifies artifacts.
    cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=standard','--cpus-per-task=1',
         '--mem=2G','--time=00:10:00','--job-name=diffuse_rep_report',
         f'--output={RUN}/logs/report_%j.out',f'--error={RUN}/logs/report_%j.err',
         '--dependency=afterany:'+':'.join(state['jobs'].values()),'--kill-on-invalid-dep=yes',
         '--wrap='+sys.executable+' '+str(RUN/'report_diffuse_replication.py')+' '+str(RUN)]
    p=subprocess.run(cmd,capture_output=True,text=True,check=True)
    state['report_job']=p.stdout.strip().split(';')[0];state['report_command']=cmd
    write(RUN/'submission.json',state)
    print('report',state['report_job'],flush=True)

if __name__=='__main__':main()
