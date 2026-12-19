"""Launch the authorized finite cohort only after its full test job succeeds."""
from pathlib import Path
import hashlib,json,subprocess,sys
run=Path(__file__).resolve().parent;root=run.parent
p=subprocess.run([sys.executable,str(run/'submit_pinned.py'),'--run-dir',str(run)],check=True)
submission=json.loads((run/'submission.json').read_text());updates=[]
for name in ['footprint_2','footprint_4','footprint_8','native_restart_8']:
 job=submission['jobs'][name]
 p=subprocess.run(['scontrol','update','JobId='+job,'Partition=gpu-a6000,gpu-a40','Features=a6000|a40'],capture_output=True,text=True)
 updates.append({'variant':name,'job':job,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr});p.check_returncode()
(run/'resource_updates.json').write_text(json.dumps(updates,indent=2)+'\n')
command=['sbatch','--parsable','--account=ml_at_uva','--partition=standard','--cpus-per-task=1','--mem=2G','--time=00:05:00','--dependency=afterany:'+submission['jobs']['summary'],'--job-name=footprint_v2_integrity',f'--output={run}/integrity_slurm.out',f'--error={run}/integrity_slurm.err','--wrap='+sys.executable+' '+str(root/'audit_footprint.py')+' '+str(run)]
p=subprocess.run(command,capture_output=True,text=True);p.check_returncode();integrity=p.stdout.strip()
(run/'integrity_submission.json').write_text(json.dumps({'job':integrity,'command':command,'stderr':p.stderr},indent=2)+'\n')
command=['sbatch','--parsable','--dependency=afterany:'+integrity,'--job-name=footprint_v2_parameters',f'--output={run}/parameters_slurm.out',f'--error={run}/parameters_slurm.err',str(run/'run_parameter_analysis.slurm')]
p=subprocess.run(command,capture_output=True,text=True);p.check_returncode()
(run/'parameter_analysis_submission.json').write_text(json.dumps({'job':p.stdout.strip(),'command':command,'analysis_sha256':hashlib.sha256((root/'analyze_footprint_parameters.py').read_bytes()).hexdigest(),'stderr':p.stderr},indent=2)+'\n')
(run/'STATUS.md').write_text('All88 unit tests passed in CPU Slurm job21586669; conditional launcher ran only after its successful exit. Four native-shading footprint controls submitted under ml_at_uva: '+', '.join(name+' '+submission['jobs'][name] for name in ['footprint_2','footprint_4','footprint_8','native_restart_8'])+'. Summary'+submission['jobs']['summary']+'; integrity audit'+integrity+'; parameter analysis'+p.stdout.strip()+'. GPU preflight requires unchanged parity tolerances.\n')
print(json.dumps(submission['jobs'],indent=2),flush=True)
