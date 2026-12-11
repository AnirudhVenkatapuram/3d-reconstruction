import hashlib,json
from pathlib import Path
base=Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1')
x=json.loads((base/'data_worker/DATA_INVENTORY.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
result={'status':'DRAFT_VALIDATION_HASHES_ONLY','source_inventory_sha256':sha(base/'data_worker/DATA_INVENTORY.json'),'scenes':{}}
for c in ('t02','t04'):
 d=x['discovery'][c];root=Path(d['pack']); val=d['validation_filenames'];train=d['renderer_training_filenames'];test=d['reporting_test_filenames']
 if set(val)&set(train) or set(val)&set(test) or len(val)!=len(set(val)):raise RuntimeError('split collision '+c)
 entries={}
 for rel in val:
  p=(root/rel).resolve()
  if not p.is_file():raise FileNotFoundError(str(p))
  entries[rel]={'resolved_path':str(p),'sha256':sha(p)}
 result['scenes'][c]={'split_manifest':d['split_manifest'],'split_manifest_sha256':d['split_manifest_sha256'],'validation':entries,'fitting_count':len(train),'validation_count':len(val),'reporting_test_count':len(test)}
out=base/'discovery_validation_hash_v1/RESULTS.json'
with out.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
print('validation hashes: t02=5 t04=15; no image pixels decoded')
