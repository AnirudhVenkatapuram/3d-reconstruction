"""Snapshot and submit a canary-gated geometric-prior study, entirely on scratch."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

DEPTH_ARM_CONFIG={
    'depth_001':dict(weight=.001,gradient_mode='coupled'),
    'depth_01':dict(weight=.01,gradient_mode='coupled'),
    'separate_all_001':dict(weight=.001,gradient_mode='separate_all'),
    'shape_frozen_001':dict(weight=.001,gradient_mode='separate_shape_frozen'),
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_run(review_root,protocol,capture,seed):
    if (capture,seed)==('t02',42):
        name=f'20261027_wriva_saliency_{protocol}_v1'
    elif (capture,seed)==('t04',42):
        name=f'20261027_wriva_rank_t04_{protocol}_v1'
    elif (capture,seed)==('t02',43):
        name=f'20261027_wriva_rank_t02_seed43_{protocol}_recovery_v1'
    else:
        raise ValueError('No audited native reference for this capture and training seed')
    directory=review_root/name
    reference=json.loads((directory/'spec.json').read_text())
    initialization=Path(reference['config']).parents[4]/'initialization.json'
    if json.loads(initialization.read_text())['seed']!=seed:
        raise RuntimeError('Reference is not the requested initial training seed')
    return directory,reference,initialization


def submit(review_root,protocol,suffix='v1',confidence_policy='quantile',reuse_native=False,
           capture='t02',seed=42,depth_arms=('depth_001','depth_01'),decision=None,reuse_quantile_study=False,
           reuse_locked_controls=False):
    repo=Path(__file__).resolve().parents[2]
    if not depth_arms or any(arm not in DEPTH_ARM_CONFIG for arm in depth_arms):
        raise ValueError('Select one or both declared depth weights')
    if reuse_locked_controls:reuse_quantile_study=True
    if reuse_quantile_study:
        if confidence_policy!='quantile':raise ValueError('Cannot reuse a different teacher mask')
        reuse_native=True
    if reuse_native and (capture,seed)!=('t02',42) and not reuse_locked_controls:
        raise ValueError('Native rendering controls cannot be reused across captures or seeds')
    reference_dir,reference,initialization=reference_run(review_root,protocol,capture,seed)
    confirmation=(capture,seed)!=('t02',42)
    if confirmation:
        if decision is None:raise ValueError('Confirmation requires a frozen discovery decision')
        choice=json.loads(Path(decision).read_text())
        if choice['confidence_policy']!=confidence_policy or choice['depth_arms']!=list(depth_arms):
            raise ValueError('Confirmation settings differ from the frozen discovery decision')
    prefix='' if not confirmation else f'{capture}_seed{seed}_'
    name=f'20261027_wriva_depth_{prefix}{protocol}_{suffix}'
    run=Path('/scratch/qzf7nj/wriva/fsgr_research')/name
    if run.exists():raise RuntimeError('Refusing to overwrite depth-control attempt')
    run.mkdir(parents=True);run=run.resolve();source=run/'source'
    pack=Path(reference['pack'])
    shutil.copytree(repo/'fsgr/fsgr',source/'python/fsgr',ignore=shutil.ignore_patterns('__pycache__'))
    teacher=review_root/f'20261027_wriva_guide_placement_{protocol}_v2/source/python/vggt'
    shutil.copytree(teacher,source/'python/vggt',ignore=shutil.ignore_patterns('__pycache__'))
    (source/'scripts').mkdir()
    for filename in ('prepare_depth_prior.py','run_depth_control.py','validate_depth_control.py',
                     'collect_depth_control.py','verify_depth_canaries.py','collect_evidence_revision.py','make_evidence_panels.py'):
        shutil.copy2(repo/'fsgr/scripts'/filename,source/'scripts'/filename)
    frozen_paper1=review_root/f'20261027_wriva_rank_t02_seed43_{protocol}_v1/source/repo/wriva_work/scripts/paper1_v2_run.py'
    shutil.copy2(frozen_paper1,source/'scripts/paper1_v2_run.py')
    shutil.copy2(repo/'wriva_work/scripts/paper1_v2_dreamsim.py',source/'scripts/paper1_v2_dreamsim.py')
    (source/'licenses').mkdir()
    license_path=Path('/scratch/qzf7nj/vggt/LICENSE')
    if license_path.is_file():
        shutil.copy2(license_path,source/'licenses/VGGT-LICENSE')
    else:
        (source/'licenses/VGGT-UPSTREAM.txt').write_text('VGGT upstream source and license: https://github.com/facebookresearch/vggt\n')
    arms=['stock_depth_output',*depth_arms]
    submitted_arms=arms[1:] if reuse_native else arms
    reference_name=f'20261027_wriva_depth_{protocol}_v1'
    if reuse_locked_controls and confirmation:
        reference_name=f'20261027_wriva_depth_{capture}_seed{seed}_{protocol}_confirmation_v1'
    reference_native=(review_root/reference_name).resolve() if reuse_native else None
    if reference_native:
        for directory in ('stock_depth_output','canary_stock_depth_output'):
            (run/directory).symlink_to(reference_native/directory,target_is_directory=True)
    if reuse_quantile_study:
        old=json.loads((reference_native/'spec.json').read_text())
        if (old['transforms_sha256']!=sha(pack/'transforms.json') or old['training_seed']!=seed or
            old.get('capture','t02')!=capture or old['protocol']!=protocol or
            old.get('confidence_policy','quantile')!=confidence_policy):
            raise RuntimeError('Reused teacher/control belongs to another training experiment')
        for arm in depth_arms:
            if arm in old['arms']:
                (run/arm).symlink_to(reference_native/arm,target_is_directory=True)
                (run/('canary_'+arm)).symlink_to(reference_native/('canary_'+arm),target_is_directory=True)
                submitted_arms.remove(arm)
    shell='''#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR=/home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/torch_extensions
'''
    shell+='export PYTHONPATH='+shlex.quote(str(source/'python'))+'\n'
    python='/home/qzf7nj/.conda/envs/ns2/bin/python'
    canary=shell
    if not reuse_quantile_study:
        canary+=shlex.join([python,'-u',str(source/'scripts/prepare_depth_prior.py'),str(run)])+'\n'
    for arm in submitted_arms:
        canary+=shlex.join([python,'-u',str(source/'scripts/run_depth_control.py'),'--run-dir',str(run),'--arm',arm,'--canary'])+'\n'
    canary+=shlex.join([python,str(source/'scripts/verify_depth_canaries.py'),str(run)])+'\n'
    (source/'canary.sh').write_text(canary)
    pilot=shell+'arms=('+ ' '.join(submitted_arms)+')\narm="${arms[${SLURM_ARRAY_TASK_ID}]}"\n'
    pilot+=shlex.join([python,'-u',str(source/'scripts/run_depth_control.py'),'--run-dir',str(run)])+' --arm "${arm}"\n'
    pilot+=shlex.join([python,str(source/'scripts/validate_depth_control.py'),str(run)])+' "${arm}"\n'
    pilot+=shlex.join(['/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python',str(source/'scripts/paper1_v2_dreamsim.py'),'--evaluation'])+' '+shlex.quote(str(run))+'/"${arm}"/validation\n'
    (source/'pilot.sh').write_text(pilot)
    spec=dict(account='ml_at_uva',protocol=protocol,capture=capture,training_seed=seed,pack=str(pack),
        transforms_sha256=sha(pack/'transforms.json'),reference_initialization=str(initialization),
        reference_initialization_sha256=sha(initialization),geometry_cache_dir=str(reference_native/'depth_cache' if reuse_quantile_study else run/'depth_cache'),
        vggt_checkpoint=reference['vggt_checkpoint'],arms=arms,submitted_arms=submitted_arms,steps=30000,
        confidence_policy=confidence_policy,reference_native_run=str(reference_native) if reference_native else None,
        depth_arm_config={arm:DEPTH_ARM_CONFIG[arm] for arm in depth_arms},reused_quantile_study=reuse_quantile_study,
        reference_validation=str(reference_dir/'stock/base_validation/metrics_dreamsim.json'),
        strong_native_validation=str(reference_dir/'stock/final_validation/metrics_dreamsim.json'),
        selection_split='Validation only; no reporting-test scores',
        hypothesis='Relative geometric supervision may address off-trajectory floaters that 2D appearance reweighting did not resolve.',
        control='Native expected-depth rendering, identical initialization, camera sampling and native ADC. Guidance weights0.001/0.01, warmup1000,ramp1000, no feature loss or saliency densification.',
        method_scope='Experimental expected-depth control inspired by DNGaussian/VGGS; not a reproduction or novelty claim.',
        references=['https://arxiv.org/abs/2403.06912','https://ojs.aaai.org/index.php/AAAI/article/view/38074'],
        source_sha256={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    if any(DEPTH_ARM_CONFIG[arm]['gradient_mode']!='coupled' for arm in depth_arms):
        spec['hypothesis']='Shape gradients under smooth depth priors may blur appearance; separate-render controls isolate depth routing and its effect on native density statistics.'
        spec['control']='All arms retain native RGB training. Compare coupled depth, separate-all depth and separate depth with scale/rotation detached; the two separate branches leave native density statistics photometric. Weight0.001, same masks/targets/init/order/recipe.'
        spec['geometric_gradient_attribution']='Separate-all versus coupled tests branch/ADC separation. Shape-frozen versus separate-all isolates shape-gradient routing. Neither implements the complete DNGaussian hard/soft objective.'
    if decision is not None:
        shutil.copy2(decision,run/'FROZEN_DISCOVERY_DECISION.json')
        spec['discovery_decision_sha256']=sha(run/'FROZEN_DISCOVERY_DECISION.json')
        spec['phase']='fixed_setting_confirmation'
    (run/'spec.json').write_text(json.dumps(spec,indent=2)+'\n');(run/'logs').mkdir()
    pointer=review_root/name
    if pointer.exists():raise RuntimeError('Review path already exists')
    pointer.symlink_to(run,target_is_directory=True)
    status={}
    def sbatch(key,resources,extra):
        cmd=['sbatch','--parsable','--account=ml_at_uva','--job-name=fsgr_depth_'+key,
            '--output='+str(run/'logs/%x_%A_%a.out'),'--error='+str(run/'logs/%x_%A_%a.err')]+resources+extra
        response=subprocess.run(cmd,text=True,capture_output=True,check=True)
        job=response.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError(response.stdout)
        status[key]=dict(job_id=job,command=cmd);(run/'submission.json').write_text(json.dumps(status,indent=2)+'\n')
        return job
    gpu=['--partition=gpu','--constraint=a6000|a40','--gres=gpu:1','--cpus-per-task=4','--mem=32G']
    gate=sbatch('canary',gpu,['--time=00:20:00',str(source/'canary.sh')])
    full=sbatch('full',gpu,['--time=00:45:00',f'--array=0-{len(submitted_arms)-1}%2','--dependency=afterok:'+gate,'--kill-on-invalid-dep=yes',str(source/'pilot.sh')])
    dependencies=full
    if reference_native:
        old=json.loads((reference_native/'spec.json').read_text())
        ready=all((reference_native/arm/'validation/metrics_dreamsim.json').exists() and
                  (reference_native/arm/'control_audit.json').exists() for arm in old['arms'])
        if not ready:
            dependencies+=':'+json.loads((reference_native/'submission.json').read_text())['full']['job_id']
    report=sbatch('report',['--partition=standard','--cpus-per-task=1','--mem=2G'],['--time=00:05:00',
        '--dependency=afterany:'+dependencies,'--wrap='+shlex.join([python,str(source/'scripts/collect_depth_control.py'),str(run)])])
    print(protocol,gate,full,report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--review-root',type=Path,required=True)
    parser.add_argument('--suffix',default='v1')
    parser.add_argument('--confidence-policy',choices=['quantile','floor_filtered'],default='quantile')
    parser.add_argument('--reuse-native-controls',action='store_true')
    parser.add_argument('--capture',choices=['t02','t04'],default='t02')
    parser.add_argument('--training-seed',type=int,choices=[42,43],default=42)
    parser.add_argument('--depth-arms',nargs='+',choices=list(DEPTH_ARM_CONFIG),default=['depth_001','depth_01'])
    parser.add_argument('--decision',type=Path)
    parser.add_argument('--reuse-quantile-study',action='store_true')
    parser.add_argument('--reuse-locked-controls',action='store_true')
    args=parser.parse_args()
    for protocol in ('reconstruction','heldout'):
        submit(args.review_root.resolve(),protocol,args.suffix,args.confidence_policy,args.reuse_native_controls,
               args.capture,args.training_seed,args.depth_arms,args.decision,args.reuse_quantile_study,args.reuse_locked_controls)
