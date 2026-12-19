from pathlib import Path
import collections,hashlib,json,os,zipfile
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
root=Path('/scratch/qzf7nj/wriva/fsgr_research')
names={'t02':'20261027_wriva_saliency_heldout_v1','t04':'20261027_wriva_rank_t04_heldout_v1'}
output={}
for cap,name in names.items():
 p=root/name/'cache'; prov=read(p/'provenance.json');index=read(p/'index.json'); att=read(root/f'20261028_{cap}_heldout_attention_cache_v1/PLAN.json'); split=read(Path(att['pack'])/'transforms.json')
 train={Path(x).stem for x in split['train_filenames']};held={Path(x).stem for x in split['val_filenames']+split['test_filenames']}; entries=index['entries']; stemset={e['stem'] for e in entries}
 meta={'single_image_context':prov.get('single_image_context'),'train_only':prov.get('train_only'),'split_hash_matches':prov.get('transforms_sha256')==att['transforms_sha256'],'input_hash_manifest_matches':prov.get('input_sha256')==att['input_sha256'],'entry_set_matches_training':stemset==train and len(stemset)==len(entries),'heldout_overlap':len(stemset&held),'checkpoint_path':prov.get('vggt_checkpoint'),'historical_checkpoint_weight_hash_recorded':False,'context_basis':'provenance single_image_context; extraction worker source not independently verified'}
 problems=[];headers=collections.Counter(); counts={'hash_records':0,'npz':0}
 for name,expected in prov['cache_sha256'].items():
  path=p/name; actual=sha(path);counts['hash_records']+=1
  if actual!=expected:problems.append({'kind':'hash','file':name,'expected':expected,'actual':actual})
 for e in entries:
  path=p/e['npz'];counts['npz']+=1
  try:
   with zipfile.ZipFile(path) as z:
    if set(z.namelist())!={'semantic.npy','structural.npy','saliency.npy','attention.npy','tokens.npy','image_h.npy','image_w.npy','patch_size.npy'}:problems.append({'kind':'keys','file':e['npz'],'keys':z.namelist()})
    for item in ('tokens.npy','saliency.npy'):
     with z.open(item) as f:
      version=np.lib.format.read_magic(f); shape,fortran,dtype=np.lib.format._read_array_header(f,version)
      desc=f'{item}:{shape}:{dtype}:fortran={fortran}';headers[desc]+=1
      wanted=((1369,2048) if item=='tokens.npy' else (518,518))
      if shape!=wanted or str(dtype)!='float16' or fortran:problems.append({'kind':'header','file':e['npz'],'detail':desc})
  except Exception as ex:problems.append({'kind':'zip_error','file':e['npz'],'error':repr(ex)})
 declared=set(prov['cache_sha256']); expected_npz={e['npz'] for e in entries}
 if not expected_npz<=declared:problems.append({'kind':'unhashed_entries','files':sorted(expected_npz-declared)})
 if not all([meta['single_image_context'] is True,meta['train_only'] is True,meta['split_hash_matches'],meta['input_hash_manifest_matches'],meta['entry_set_matches_training'],meta['heldout_overlap']==0]): problems.append({'kind':'metadata_or_exposure'})
 output[cap]={'counts':counts,'headers':dict(headers),'metadata':meta,'provenance_sha256':sha(p/'provenance.json'),'index_sha256':sha(p/'index.json'),'problems':problems}
output['job_id']=os.environ.get('SLURM_JOB_ID');output['status']='PASS_ENUMERATED' if all(not output[x]['problems'] for x in names) else 'MISMATCH'
path=Path(__file__).parent/'RESULTS.json'
if path.exists():raise RuntimeError('preserve original receipt')
path.write_text(json.dumps(output,indent=2)+'\n')
if output['status']!='PASS_ENUMERATED':raise SystemExit(1)
