from pathlib import Path
import hashlib,json,shlex,shutil,subprocess

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
root=Path(__file__).resolve().parent;repo=root.parents[1]/'github/jhapl-nerf';python='/home/qzf7nj/.conda/envs/ns2/bin/python'
for protocol in ['reconstruction','heldout']:
 name=f'20261027_wriva_free_space_{protocol}_v1';run=Path('/scratch/qzf7nj/wriva/fsgr_research')/name
 if run.exists():raise RuntimeError('Preserve previous free-space experiment')
 run.mkdir();run=run.resolve();source=run/'source';(source/'scripts').mkdir(parents=True);(run/'logs').mkdir()
 parent=root/f'20261027_wriva_depth_{protocol}_v1';parent_spec=json.loads((parent/'spec.json').read_text());teacher=root/f'20261027_wriva_depth_{protocol}_v2'
 shutil.copytree(repo/'fsgr/fsgr',source/'python/fsgr',ignore=shutil.ignore_patterns('__pycache__'))
 for filename in ['run_free_space_control.py','validate_depth_control.py','collect_evidence_revision.py']:
  shutil.copy2(repo/'fsgr/scripts'/filename,source/'scripts'/filename)
 shutil.copy2(parent/'source/scripts/paper1_v2_run.py',source/'scripts/paper1_v2_run.py');shutil.copy2(repo/'wriva_work/scripts/paper1_v2_dreamsim.py',source/'scripts/paper1_v2_dreamsim.py')
 arms=['disabled','free_0001','free_001']
 verify="""from pathlib import Path
import json,sys
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());audits={}
for arm in spec['arms']:
 a=json.loads((run/('canary_'+arm)/'control_audit.json').read_text());s=a['statistics']
 assert a['iterations']==2200 and a['initial_count']==50000 and a['initial_parameters_identical_to_native']
 assert not a['reporting_test_scored'] and not a['output_depth_during_training']
 assert s['active_steps']>=1000 and s['full_strength_seen'] and s['sampler_rng_unchanged']
 if arm!='disabled':assert s['gradient_route_audit']['native_projection_untouched']
 audits[arm]=a
(run/'CANARIES_PASSED.json').write_text(json.dumps({'passed':True,'audits':audits},indent=2)+'\\n')
print('CANARIES_PASSED')
"""
 (source/'scripts/verify.py').write_text(verify)
 shell=(root/f'20261027_wriva_sweeps_{protocol}_v1/source/render.sh').read_text().split('export PYTHONPATH=')[0];shell+='export PYTHONPATH='+shlex.quote(str(source/'python'))+'\n'
 canary=shell
 for arm in arms:canary+=shlex.join([python,'-u',str(source/'scripts/run_free_space_control.py'),'--run-dir',str(run),'--arm',arm,'--canary'])+'\n'
 canary+=shlex.join([python,str(source/'scripts/verify.py'),str(run)])+'\n';(source/'canary.sh').write_text(canary)
 full=shell+'arms=('+' '.join(arms)+')\narm="${arms[${SLURM_ARRAY_TASK_ID}]}"\n';full+=shlex.join([python,'-u',str(source/'scripts/run_free_space_control.py'),'--run-dir',str(run)])+' --arm "${arm}"\n';full+=shlex.join([python,str(source/'scripts/validate_depth_control.py'),str(run)])+' "${arm}"\n';full+=shlex.join(['/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python',str(source/'scripts/paper1_v2_dreamsim.py'),'--evaluation'])+' '+shlex.quote(str(run))+'/"${arm}"/validation\n';(source/'full.sh').write_text(full)
 spec=dict(account='ml_at_uva',capture='t02',training_seed=42,protocol=protocol,pack=parent_spec['pack'],arms=arms,steps=30000,
  geometry_cache_dir=str((teacher/'depth_cache').resolve()),reference_initialization=parent_spec['reference_initialization'],reference_initialization_sha256=sha(parent_spec['reference_initialization']),
  reference_native_rgb=str(root/f'20261027_wriva_geometry_init_{protocol}_v1/native_rgb/validation/metrics_dreamsim.json'),reference_native_depth_output=str(parent/'stock_depth_output/validation/metrics_dreamsim.json'),strong_native_validation=parent_spec['strong_native_validation'],
  hypothesis='Conservative metric empty-space samples may discourage near-camera opacity shells that affine-normalized depth and post-hoc removal did not reliably fix.',
  control='All arms compute the same16 training-ray samples/density graph, with disabled weight0 versus0.0001/0.001. Native RGB3 renderer, same50k initial tensors/30k recipe/ADC/poses/camera order. Shape detached only in prior. No online teacher or test inputs.',
  prior='Training-only floor-filtered VGGT depth; negative camera-z samples between native near0.01 and one quarter of trusted teacher depth. World Gaussian opacity-density surrogate, no exact-surface fitting.',
  references=['https://openaccess.thecvf.com/content/CVPR2023/html/Yang_FreeNeRF_Improving_Few-Shot_Neural_Rendering_With_Free_Frequency_Regularization_CVPR_2023_paper.html'],
  method_scope='Inspired Gaussian occlusion/empty-space control, not a full FreeNeRF reproduction or a validated FSGR method.',reporting_test_scored=False,
  source_sha256={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
 (run/'spec.json').write_text(json.dumps(spec,indent=2)+'\n');(root/name).symlink_to(run,target_is_directory=True);status={}
 def sbatch(key,resources,extra):
  cmd=['sbatch','--parsable','--account=ml_at_uva','--job-name=fsgr_free_space_'+key,'--output='+str(run/'logs/%x_%A_%a.out'),'--error='+str(run/'logs/%x_%A_%a.err')]+resources+extra
  job=subprocess.run(cmd,check=True,text=True,capture_output=True).stdout.strip().split(';')[0];assert job.isdigit();status[key]={'job_id':job,'command':cmd};(run/'submission.json').write_text(json.dumps(status,indent=2)+'\n');return job
 gpu=['--partition=gpu','--constraint=a6000|a40','--gres=gpu:1','--cpus-per-task=4','--mem=32G']
 gate=sbatch('canary',gpu,['--time=00:20:00',str(source/'canary.sh')]);full=sbatch('full',gpu,['--time=00:50:00','--array=0-2%3','--dependency=afterok:'+gate,'--kill-on-invalid-dep=yes',str(source/'full.sh')]);print(protocol,gate,full,flush=True)
