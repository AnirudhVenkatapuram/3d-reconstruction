from pathlib import Path
import hashlib,json,shutil,subprocess
base=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
decision=read(base/'20261029_dropout_joint_decision_v1/DECISION.json')
if decision.get('selected_next_stage')!='fallback' or decision['status']!='next_correctness_stage_released':
 print('No consistency crop jobs needed for this branch');raise SystemExit(0)
study=Path(read(base/'20261029_dropout_joint_decision_v1/PLAN.json')['fallback'])
source=base/'20261029_t02_structural_crops_dropout_v1'
dst=Path('/scratch/qzf7nj/wriva/fsgr_research/20261029_t02_structural_crops_consistency_v1')
if dst.exists():raise RuntimeError('Preserve existing consistency crop stage')
dst.mkdir();dst=dst.resolve();(base/dst.name).symlink_to(dst,target_is_directory=True)
plan=read(source/'PLAN.json');s=read(study/'PLAN.json')
for name in ['REGIONS.json','score_structural_crops.py']:shutil.copy2(source/name,dst/name)
plan.update(output=str(dst),tasks=s['tasks'],regions=str(dst/'REGIONS.json'),script_sha256=sha(dst/'score_structural_crops.py'),input_sha256={str(study/'PLAN.json'):sha(study/'PLAN.json'),str(dst/'REGIONS.json'):sha(dst/'REGIONS.json'),**{str(Path(v)/'spec.json'):sha(Path(v)/'spec.json') for v in s['cases'].values()}},expected_cases=15,scope='Same fixed exploratory t02 crops on conditional consistency fallback; no reporting scoring')
(dst/'PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
(dst/'score.sh').write_text((source/'score.sh').read_text().replace(str(source.resolve()),str(dst)))
text=(source/'release.py').read_text()
old=next(line for line in text.splitlines() if line.startswith('study=Path('))
text=text.replace(old,'study=Path('+repr(str(study))+')')
(dst/'release.py').write_text(text)
(dst/'release.sh').write_text('#!/bin/bash\nset -euo pipefail\npython '+str(dst/'release.py')+'\n')
verify=read(study/'execution.json')['jobs']['verify']['job_id']
cmd=['sbatch','--parsable','--account=ml_at_uva','--partition=standard','--cpus-per-task=1','--mem=2G','--time=00:05:00','--dependency=afterok:'+verify,'--kill-on-invalid-dep=yes','--job-name=fsgr_rdr_crop_release','--output='+str(dst/'release_%j.out'),'--error='+str(dst/'release_%j.err'),str(dst/'release.sh')]
jid=subprocess.check_output(cmd,text=True).strip();(dst/'RELEASE_RECEIPT.json').write_text(json.dumps(dict(job_id=jid,command=cmd),indent=2)+'\n');print(jid)
