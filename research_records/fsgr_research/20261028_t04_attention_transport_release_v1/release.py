from pathlib import Path
import hashlib,json,subprocess
p=Path(__file__).with_name('RELEASE_PLAN.json');d=json.loads(p.read_text())
for name,h in d['pins'].items():
 if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise RuntimeError('Release input changed: '+name)
r=subprocess.run(d['command'],capture_output=True,text=True,check=True)
Path(__file__).with_name('RELEASED.json').write_text(json.dumps(dict(status='canaries_submitted',stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
print(r.stdout)
