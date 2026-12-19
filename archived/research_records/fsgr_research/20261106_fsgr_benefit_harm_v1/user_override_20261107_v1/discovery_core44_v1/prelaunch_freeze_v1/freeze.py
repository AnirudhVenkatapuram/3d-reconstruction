import hashlib,json,os
from pathlib import Path
R=Path(__file__).resolve().parent
AUDIT=R.parents[1]/'b1_discovery_data_audit_20261107_v2/RESULT_22611991.json'
EXPECTED='63a8106859352b3b780ad670c7ff61928eae3cb7780c5aebe3609e55053fc54e'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
if sha(AUDIT)!=EXPECTED:raise RuntimeError('prior input audit changed')
a=json.loads(AUDIT.read_text());out={'audit_sha256':EXPECTED,'scenes':{},'status':'DRAFT_INPUT_LOCK_NOT_RELEASE'}
for capture in ('t02','t04'):
 scene=a['scenes'][capture];pack=Path('/scratch/qzf7nj/wriva/paper1_v2/splits')/capture/'heldout/100';tr=json.loads((pack/'transforms.json').read_text())
 cache=Path('/scratch/qzf7nj/wriva/fsgr_research')/('20261027_wriva_saliency_heldout_v1/cache' if capture=='t02' else '20261027_wriva_rank_t04_heldout_v1/cache')
 attention=Path('/scratch/qzf7nj/wriva/fsgr_research')/('20261028_'+capture+'_heldout_attention_cache_v1/attention')
 files={};
 for record in scene['train_rgb']:
  p=pack/record['name'];h=sha(p)
  if h!=record['sha256']:raise RuntimeError('training RGB changed '+str(p))
  files[str(p)]=h
 for record in scene['token_cache']:
  p=cache/record['filename'];h=sha(p)
  if h!=record['sha256']:raise RuntimeError('tokens changed '+str(p))
  files[str(p)]=h
 for name in tr['val_filenames']:
  p=pack/name;files[str(p)]=sha(p)
 for stem in [Path(x).stem for x in tr['train_filenames']]:
  p=attention/(stem+'.npz');files[str(p)]=sha(p)
 out['scenes'][capture]={'files':files,'train_count':len(scene['train_rgb']),'val_count':len(tr['val_filenames']),'token_count':len(scene['token_cache']),'map_count':len(tr['train_filenames'])}
with (R/'INPUT_LOCK.json').open('x') as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
print('INPUT_LOCK CREATED', {k:(v['train_count'],v['val_count'],v['map_count']) for k,v in out['scenes'].items()})
