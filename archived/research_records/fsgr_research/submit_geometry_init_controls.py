from pathlib import Path
import hashlib,json,shlex,shutil,subprocess

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
root=Path(__file__).resolve().parent;repo=root.parents[1]/'github/jhapl-nerf';python='/home/qzf7nj/.conda/envs/ns2/bin/python'
for protocol in ['reconstruction','heldout']:
 name=f'20261027_wriva_geometry_init_{protocol}_v1';run=Path('/scratch/qzf7nj/wriva/fsgr_research')/name
 if run.exists():raise RuntimeError('Preserve earlier initialization attempt')
 run.mkdir();run=run.resolve();source=run/'source';(source/'scripts').mkdir(parents=True)
 parent=root/f'20261027_wriva_depth_{protocol}_v1';parent_spec=json.loads((parent/'spec.json').read_text());pack=Path(parent_spec['pack'])
 shutil.copytree(repo/'fsgr/fsgr',source/'python/fsgr',ignore=shutil.ignore_patterns('__pycache__'))
 for filename in ['run_geometry_initialization.py','validate_depth_control.py','collect_geometry_initialization.py','collect_evidence_revision.py']:
  shutil.copy2(repo/'fsgr/scripts'/filename,source/'scripts'/filename)
 shutil.copy2(repo/'wriva_work/scripts/paper1_v2_dreamsim.py',source/'scripts/paper1_v2_dreamsim.py')
 runner=(parent/'source/scripts/paper1_v2_run.py').read_text();assert runner.count("mode='explicit_random'")==1
 runner=runner.replace("mode='explicit_random'","mode=getattr(self, '_initialization_mode', 'explicit_random')")
 (source/'scripts/paper1_v2_run.py').write_text(runner)
 probe=(root/'20261027_training_depth_consistency_v1').resolve();cloud=probe/protocol/'consistent_training_points.npz';provenance=probe/protocol/'RESULTS.json'
 inputs=[cloud,provenance,probe/'probe.py',Path(parent_spec['reference_initialization']),Path(parent_spec['geometry_cache_dir'])/'index.json',pack/'transforms.json']
 arms=['native_rgb','prior_geometry','prior_geometry_rgb']
 spec=dict(account='ml_at_uva',capture='t02',training_seed=42,protocol=protocol,pack=str(pack),arms=arms,
  steps=30000,point_cloud=str(cloud),point_cloud_provenance=str(provenance),depth_cache_index=parent_spec['geometry_cache_dir']+'/index.json',
  reference_initialization=parent_spec['reference_initialization'],
  reference_depth_output=str(parent/'stock_depth_output/validation/metrics_dreamsim.json'),strong_native_validation=parent_spec['strong_native_validation'],
  hypothesis='Geometry initialization may reduce dependence on random Gaussian locations without adding a refinement objective. Isolate geometry and initial RGB at the same50k primitive count.',
  teacher_rule='Training-only quantile depth targets; sample1024 pixels/frame, retain points consistent within10% depth in at least2 of4 nearest training cameras; select50000 without replacement with seed42.',
  control='Native RGB renderer/photometry/ADC/30k recipe; same initial quaternions, opacity and unused SH coefficients. Geometry-only preserves native DC colors; geometry+RGB changes DC from training pixels. No feature/depth losses.',
  source_runner_parent_sha256=sha(parent/'source/scripts/paper1_v2_run.py'),runner_patch='Only initialization ledger mode label reads the geometry-hook attribute; native algorithm unchanged.',
  input_sha256={str(path):sha(path) for path in inputs},source_sha256={})
 shell=(root/f'20261027_wriva_sweeps_{protocol}_v1/source/render.sh').read_text().split('export PYTHONPATH=')[0]
 shell+='export PYTHONPATH='+shlex.quote(str(source/'python'))+'\n'
 canary=shell
 for arm in arms:canary+=shlex.join([python,'-u',str(source/'scripts/run_geometry_initialization.py'),'--run-dir',str(run),'--arm',arm,'--canary'])+'\n'
 canary+=shlex.join([python,str(source/'scripts/verify.py'),str(run)])+'\n';(source/'canary.sh').write_text(canary)
 verify="""from pathlib import Path
import json,sys
run=Path(sys.argv[1]);spec=json.loads((run/'spec.json').read_text());audits={}
for arm in spec['arms']:
 a=json.loads((run/('canary_'+arm)/'initialization_audit.json').read_text())
 assert a['iterations']==2200 and a['initialization']['initial_count']==50000 and not a['reporting_test_scored']
 assert not a['geometry_loss'] and not a['feature_loss'] and not a['output_depth_during_training']
 assert a['coordinates']['pose_max_absolute_error']<=1e-6
 audits[arm]=a
(run/'CANARIES_PASSED.json').write_text(json.dumps({'passed':True,'audits':audits},indent=2)+'\\n')
print('CANARIES_PASSED')
"""
 (source/'scripts/verify.py').write_text(verify)
 full=shell+'arms=('+' '.join(arms)+')\narm="${arms[${SLURM_ARRAY_TASK_ID}]}"\n'
 full+=shlex.join([python,'-u',str(source/'scripts/run_geometry_initialization.py'),'--run-dir',str(run)])+' --arm "${arm}"\n'
 full+=shlex.join([python,str(source/'scripts/validate_depth_control.py'),str(run)])+' "${arm}"\n'
 full+=shlex.join(['/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python',str(source/'scripts/paper1_v2_dreamsim.py'),'--evaluation'])+' '+shlex.quote(str(run))+'/"${arm}"/validation\n';(source/'full.sh').write_text(full)
 spec['source_sha256']={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()};(run/'spec.json').write_text(json.dumps(spec,indent=2)+'\n');(run/'logs').mkdir();(root/name).symlink_to(run,target_is_directory=True)
 status={}
 def sbatch(key,resources,extra):
  cmd=['sbatch','--parsable','--account=ml_at_uva','--job-name=fsgr_geo_init_'+key,'--output='+str(run/'logs/%x_%A_%a.out'),'--error='+str(run/'logs/%x_%A_%a.err')]+resources+extra
  job=subprocess.run(cmd,check=True,text=True,capture_output=True).stdout.strip().split(';')[0];assert job.isdigit();status[key]={'job_id':job,'command':cmd};(run/'submission.json').write_text(json.dumps(status,indent=2)+'\n');return job
 gpu=['--partition=gpu','--constraint=a6000|a40','--gres=gpu:1','--cpus-per-task=4','--mem=32G']
 gate=sbatch('canary',gpu,['--time=00:15:00',str(source/'canary.sh')]);full=sbatch('full',gpu,['--time=00:45:00','--array=0-2%3','--dependency=afterok:'+gate,'--kill-on-invalid-dep=yes',str(source/'full.sh')]);report=sbatch('report',['--partition=standard','--cpus-per-task=1','--mem=2G'],['--time=00:05:00','--dependency=afterany:'+full,'--wrap='+shlex.join([python,str(source/'scripts/collect_geometry_initialization.py'),str(run)])]);print(protocol,gate,full,report,flush=True)
