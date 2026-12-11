import hashlib,json,subprocess
from pathlib import Path
plan=Path(__file__).with_name('RELEASE_PLAN.json')
r=json.loads(plan.read_text())
for name,h in r['pins'].items():
 if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise RuntimeError('Frozen release input changed: '+name)
p=subprocess.run(r['command'],check=True,capture_output=True,text=True)
Path(__file__).with_name('RELEASED.json').write_text(json.dumps(dict(status='canaries_submitted_no_quality_selection',stdout=p.stdout,stderr=p.stderr,training_stage=r['training_stage']),indent=2)+'\n')
print(p.stdout)
