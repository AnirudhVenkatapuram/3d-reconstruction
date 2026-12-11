from pathlib import Path
import hashlib,json,os

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
root=Path('/scratch/qzf7nj/wriva/fsgr_research'); results={}; teacher={}
for cap in ('t02','t04'):
 base=root/f'20261028_{cap}_heldout_attention_cache_v1'; plan=read(base/'PLAN.json'); prov=read(base/'attention/provenance.json'); pack=Path(plan['pack']); derived=root/f'20261101_{cap}_paired_growth_attribution_v1'; derivplan=read(derived/'PLAN.json')
 checks=[]
 for name,expected in prov['cache_sha256'].items():
  p=base/'attention'/name; checks.append(('cache',str(p),expected,sha(p)))
 for name,expected in plan['input_sha256'].items():
  p=pack/name;checks.append(('train_rgb',str(p),expected,sha(p)))
 for name,expected in derivplan['input_sha256'].items():
  p=Path(name)
  if p.parent==derived/'guides': checks.append(('derived_guide',str(p),expected,sha(p)))
 for name,expected in plan['checkpoint_sha256'].items():
  if name not in teacher:teacher[name]={'expected':expected,'actual':sha(name)}
  elif teacher[name]['expected']!=expected: raise RuntimeError('teacher identities differ')
 results[cap]={'counts':{k:sum(1 for x in checks if x[0]==k) for k in ('cache','train_rgb','derived_guide')},'mismatches':[{'kind':a,'path':b,'expected':c,'actual':d} for a,b,c,d in checks if c!=d]}
results['teacher']=teacher
results['job_id']=os.environ.get('SLURM_JOB_ID');results['status']='PASS' if all(not results[x]['mismatches'] for x in ('t02','t04')) and all(x['actual']==x['expected'] for x in teacher.values()) else 'MISMATCH'
out=Path(__file__).parent/'HASH_RESULTS.json'
if out.exists():raise RuntimeError('preserve existing receipt')
out.write_text(json.dumps(results,indent=2)+'\n')
if results['status']!='PASS':raise SystemExit(1)
