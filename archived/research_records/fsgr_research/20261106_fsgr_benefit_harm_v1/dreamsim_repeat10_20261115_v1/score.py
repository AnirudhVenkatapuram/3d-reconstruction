import json,hashlib,importlib.metadata,os
from pathlib import Path
import torch
from PIL import Image
from dreamsim import dreamsim
R=Path(__file__).resolve().parent
source=R.parent/'publication_revision_20261113_v1/RECOVERED_ATTENTION_AUDIT.json'
d=json.loads(source.read_text());rows=[x for x in d['rows'] if x['policy']=='permuted']
assert len(rows)==4
assert importlib.metadata.version('dreamsim')=='0.2.1'
assert 'RTX A6000' in torch.cuda.get_device_name()
model,pre=dreamsim(pretrained=True,dreamsim_type='open_clip_vitb32',device='cuda',cache_dir='/scratch/qzf7nj/models/dreamsim');model.eval().requires_grad_(False)
records=[]
for repeat in range(10):
 for row in rows:
  per=[]
  for v in row['per_view']:
   with Image.open(v['gt']) as a,Image.open(v['pred']) as b,torch.no_grad():
    score=float(model(pre(a.convert('RGB')).cuda(),pre(b.convert('RGB')).cuda()).item())
   per.append(dict(id=v['id'],dreamsim=score,original=v['metrics']['dreamsim']))
  records.append(dict(repeat=repeat+1,seed=row['seed'],arm=row['arm'],mean=sum(v['dreamsim'] for v in per)/len(per),per_view=per))
contrasts=[]
for seed in (42,43):
 for repeat in range(1,11):
  pair={x['arm']:x['mean'] for x in records if x['seed']==seed and x['repeat']==repeat}
  contrasts.append(dict(seed=seed,repeat=repeat,C11_minus_C00=pair['C11']-pair['C00']))
result=dict(status='COMPLETE_SCORING_ONLY',model='open_clip_vitb32',version=importlib.metadata.version('dreamsim'),job=os.environ.get('SLURM_JOB_ID'),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),records=records,contrasts=contrasts,limits='Ten rescoring passes of identical saved images with one frozen eval-mode model; no independent training replicates.')
with (R/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
for seed in (42,43):
 vals=[x['C11_minus_C00'] for x in contrasts if x['seed']==seed];print(seed,dict(min=min(vals),max=max(vals),mean=sum(vals)/len(vals)))
