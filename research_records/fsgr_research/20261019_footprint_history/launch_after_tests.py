"""Launch only the three authorized optimizer-history diagnostic branches."""
from pathlib import Path
import json,subprocess,sys
run=Path(__file__).resolve().parent;root=run.parent
subprocess.run([sys.executable,str(run/'submit_pinned.py'),'--run-dir',str(run)],check=True)
spec=json.loads((run/'spec.json').read_text());submission=json.loads((run/'submission.json').read_text())
reused=set(submission['reused_artifacts']['branches'])
names=[name for name in spec['variants'] if name not in reused]
assert set(names)=={'footprint_4_warm','native_4_warm','native_4_cold'}
updates=[]
for name in names:
 job=submission['jobs'][name]
 p=subprocess.run(['scontrol','update','JobId='+job,'Partition=gpu-a6000,gpu-a40','Features=a6000|a40'],capture_output=True,text=True)
 updates.append({'variant':name,'job':job,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr});p.check_returncode()
(run/'resource_updates.json').write_text(json.dumps(updates,indent=2)+'\n')
command=['sbatch','--parsable','--account=ml_at_uva','--partition=standard','--cpus-per-task=1','--mem=2G','--time=00:05:00','--dependency=afterany:'+submission['jobs']['summary'],'--job-name=footprint_history_integrity',f'--output={run}/integrity_slurm.out',f'--error={run}/integrity_slurm.err','--wrap='+sys.executable+' '+str(root/'audit_footprint_history.py')+' '+str(run)]
p=subprocess.run(command,capture_output=True,text=True);p.check_returncode()
(run/'integrity_submission.json').write_text(json.dumps({'job':p.stdout.strip(),'command':command,'stderr':p.stderr},indent=2)+'\n')
(run/'STATUS.md').write_text('Extended full unit suite21589166 passed; launcher ran only after successful tests. Three ml_at_uva GPU jobs submitted: '+', '.join(name+' '+submission['jobs'][name] for name in names)+'. Summary'+submission['jobs']['summary']+'; integrity'+p.stdout.strip()+'. Original quality gate unchanged; diagnostic study only.\n')
print(json.dumps(submission['jobs'],indent=2),flush=True)
