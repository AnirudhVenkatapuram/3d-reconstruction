from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shlex,shutil,subprocess
root=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf');repo=root/'github/jhapl-nerf';review=root/'local_artifacts/fsgr_research'
run=Path('/scratch/qzf7nj/wriva/fsgr_research/20261028_camera_clearance_confirmation_v1').resolve();run.mkdir();(run/'source').mkdir();(run/'logs').mkdir()
(review/run.name).symlink_to(run,target_is_directory=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
shutil.copytree(repo/'fsgr/fsgr',run/'source/python/fsgr',ignore=shutil.ignore_patterns('__pycache__'))
for file in ['probe_locked_camera_clearance.py','collect_camera_clearance.py','collect_evidence_revision.py']:
 shutil.copy2(repo/'fsgr/scripts'/file,run/'source'/file)
for file in ['paper1_v2_dreamsim.py','score_cached_dreamsim.py']:
 shutil.copy2(review/'20261027_camera_clearance_screen_v1/source'/file,run/'source'/file)
cases=[]
for cap in ['t04_seed42','t02_seed43']:
 base=review/f'20261027_wriva_depth_{cap}_heldout_confirmation_v1';prior=json.loads((base/'spec.json').read_text())['geometry_cache_dir']
 for arm in ['stock_depth_output','depth_001']:
  field=base/arm;config=next(field.glob('training/*/splatfacto/fixed/config.yml')).resolve();checkpoint=config.parent/'nerfstudio_models/step-000029999.ckpt';reference=(field/'validation/metrics_dreamsim.json').resolve()
  env=json.loads((field/'environment.json').read_text());assert env['gpu']=='NVIDIA RTX A6000'
  inputs=[config,checkpoint,reference,Path(prior)/'index.json']
  cases.append(dict(name=f'{cap}_{arm}',protocol='heldout',config=str(config),reference_validation=str(reference),depth_cache=prior,input_sha256={str(p):sha(p)for p in inputs}))
spec=dict(created_utc=datetime.now(timezone.utc).isoformat(),account='ml_at_uva',hardware='NVIDIA RTX A6000',cases=cases,variants=['frozen','empty25'],radius_fraction=.25,confidence='existing training mask intersect rawconfidence>1; per-camera fifth-percentile depth',
 decision='Freeze the same unguarded quarter-radius opacity mask before scoring all four held-out capture/seed confirmation fields. No setting selection per view or checkpoint. Both coupled-depth and native-depth-output fields retained, including any failures.',
 discovery='/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_camera_clearance_screen_v1/RESULTS.json',
 scope='Post-hoc diagnostic; no training or optimizer updates. Training-only radii, no reporting tests, compare with identical frozen fields; no geometry-accuracy/compression claim.',reporting_test_scored=False,
 source_sha256={str(p.relative_to(run/'source')):sha(p)for p in (run/'source').rglob('*.py')})
(run/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
python='/home/qzf7nj/.conda/envs/ns2/bin/python'
script='''#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PYTHONNOUSERSITE=1
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export OMP_NUM_THREADS=4
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/torch_extensions
'''+f'export PYTHONPATH={shlex.quote(str(run/"source/python"))}\n'+''.join(shlex.join([python,str(run/'source'/script),str(run)])+'\n'for script in ['probe_locked_camera_clearance.py','score_cached_dreamsim.py','collect_camera_clearance.py'])
(run/'source/run.sh').write_text(script)
subprocess.run(['bash','-n',str(run/'source/run.sh')],check=True)
cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=gpu','--constraint=a6000','--gres=gpu:1','--cpus-per-task=4','--mem=32G','--time=00:25:00','--job-name=fsgr_clearance_confirm',f'--output={run}/logs/%j.out',f'--error={run}/logs/%j.err',str(run/'source/run.sh')]
job=subprocess.check_output(cmd,text=True).strip();(run/'submission.json').write_text(json.dumps(dict(job_id=job,command=cmd,spec_sha256=sha(run/'spec.json'),script_sha256=sha(run/'source/run.sh')),indent=2)+'\n');print(job,str(run))
