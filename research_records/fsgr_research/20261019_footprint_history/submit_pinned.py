"""Prepare and submit a finite, matched exploratory architecture pilot."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args();run=args.run_dir.resolve();root=Path(__file__).resolve().parents[2]
    run.mkdir(parents=True,exist_ok=True)
    if not (run/"spec.json").exists():
        if (run/"source").exists():raise RuntimeError("Incomplete snapshot: inspect before retrying")
        source=run/"source"
        shutil.copytree(root/"fsgr/fsgr",source/"python/fsgr",ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(Path('/scratch/qzf7nj/vggt/vggt'),source/"python/vggt",ignore=shutil.ignore_patterns("__pycache__"))
        (source/"scripts").mkdir()
        for name in ["run_dreamsim_metrics.py","slurm_common.sh"]:
            shutil.copy2(root/"wriva_work/scripts"/name,source/"scripts"/name)
        for name in ["sbatch_bounded_pilot.slurm","collect_bounded_pilot.py"]:
            shutil.copy2(root/"fsgr/scripts"/name,source/"scripts"/name)
        base=Path('/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100_train_incl')
        config=base/'fsgr_corrected_20261017_corrected_cuda128/A0_splatfacto/reconstruction/splatfacto/corrected/config.yml'
        checkpoint=config.parent/'nerfstudio_models/step-000029999.ckpt'
        assert config.exists() and checkpoint.exists()
        spec={"run_dir":str(run),"config":str(config),"checkpoint":str(checkpoint),"pack":str(base),
            "cache":str(base/'fsgr_cache'),"vggt_checkpoint":'/home/qzf7nj/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9',
            "dreamsim_python":'/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python',
            "seed":42,"steps":600,"feature_every":5,"gradient_ratio":.25,"epsilon":.05,"learning_rate":.02,
            "feature_targets":"matched",
            "allocation_views":[0,16,33,50,67,84],"account":"ml_at_uva",
            "selection_protocol":"Select architecture on val 086-090; test 091-100 is reporting only. Original dense recreation train views retained.",
            "variants":{
                "dense_photo":{"fraction":1.,"selection":"utility","feature":False},
                "dense_guided":{"fraction":1.,"selection":"utility","feature":True},
                "random_sparse":{"fraction":.1,"selection":"random","feature":True},
                "utility_sparse":{"fraction":.1,"selection":"utility","feature":True},
                "utility_sparse_photo":{"fraction":.1,"selection":"utility","feature":False}},
            "created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source_sha256":{str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}}
        (run/"spec.json").write_text(json.dumps(spec,indent=2)+'\n')
    spec=json.loads((run/"spec.json").read_text())
    for name,digest in spec['source_sha256'].items():
        assert hashlib.sha256((run/'source'/name).read_bytes()).hexdigest()==digest,name
    print('Prepared',run,flush=True)
    if args.prepare_only:return
    (run/'logs').mkdir(exist_ok=True)
    status_file=run/'submission.json';status=json.loads(status_file.read_text()) if status_file.exists() else {"jobs":{},"attempts":[]}
    reused=set(status.get('reused_artifacts',{}).get('branches',[]))
    for name in reused:
        # Slurm forgets completed job IDs after MinJobAge. Completed artifact
        # reuse must validate the results rather than add expired dependencies.
        assert name in status['jobs']
        for split in ['val','test']:
            score=json.loads((run/name/(split+'.json')).read_text())['aggregate']['dreamsim']
            assert isinstance(score,(int,float)) and math.isfinite(score)
        if name=='audit':assert (run/name/'allocation.pt').exists()
    def submit(key,extra):
        if key in status['jobs']:return status['jobs'][key]
        command=['sbatch','--parsable','--account=ml_at_uva',f'--output={run}/logs/%x_%j.out',f'--error={run}/logs/%x_%j.err']+extra
        response=subprocess.run(command,text=True,capture_output=True,timeout=45)
        status['attempts'].append({'key':key,'command':command,'stdout':response.stdout,'stderr':response.stderr,'returncode':response.returncode})
        if response.returncode:
            status_file.write_text(json.dumps(status,indent=2)+'\n');raise RuntimeError(response.stderr)
        job=response.stdout.strip().split(';')[0];assert job.isdigit()
        status['jobs'][key]=job;status_file.write_text(json.dumps(status,indent=2)+'\n');print(key,job,flush=True);return job
    shell=str(run/'source/scripts/sbatch_bounded_pilot.slurm')
    pre=submit('audit',[f'--export=ALL,RESEARCH_RUN={run},RESEARCH_STAGE=audit','--mem=32G','--time=00:30:00','--job-name=bounded_audit',shell])
    jobs=[]
    pilot_time='00:10:00' if spec.get('study') in ['spatial_haar','appearance_controls','attribute_interventions','attribute_training','footprint','footprint_history'] else '00:45:00'
    for variant in spec['variants']:
        dependency=[] if 'audit' in reused else ['--dependency=afterok:'+pre]
        job=submit(variant,[f'--export=ALL,RESEARCH_RUN={run},RESEARCH_STAGE=pilot,RESEARCH_VARIANT={variant}']+
            dependency+['--kill-on-invalid-dep=yes','--mem=32G','--time='+pilot_time,'--job-name=bounded_'+variant,shell])
        if variant not in reused:jobs.append(job)
    dependencies=([pre] if 'audit' not in reused else [])+jobs
    submit('summary',['--partition=standard','--cpus-per-task=1','--mem=2G','--time=00:10:00',
        '--dependency=afterany:'+':'.join(dependencies),'--job-name=bounded_summary',
        '--wrap=/home/qzf7nj/.conda/envs/ns2/bin/python '+str(run/'source/scripts/collect_bounded_pilot.py')+' '+str(run)])


if __name__=='__main__':main()
