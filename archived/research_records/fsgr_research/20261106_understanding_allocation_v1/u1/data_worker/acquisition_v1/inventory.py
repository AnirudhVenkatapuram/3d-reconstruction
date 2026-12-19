#!/usr/bin/env python3
import hashlib,json,os,struct,pathlib
base=pathlib.Path('/scratch/qzf7nj/wriva/fsgr_research/20261106_understanding_allocation_data_v1')
out=pathlib.Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1')
scene_paths={'mip360_bicycle':'mip360/bicycle','mip360_garden':'mip360/garden','mip360_room':'mip360/room','tanks_temples_train':'3dgs/tandt/train','tanks_temples_truck':'3dgs/tandt/truck','deep_blending_playroom':'3dgs/db/playroom'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def images_bin(p):
 result=[]
 with p.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0]
  for _ in range(n):
   record=f.read(64)
   iid,*rest=struct.unpack('<i7di',record)
   raw=bytearray()
   while True:
    b=f.read(1)
    if not b: raise ValueError('truncated image name')
    if b==b'\0':break
    raw.extend(b)
   name=raw.decode('utf8')
   n2=struct.unpack('<Q',f.read(8))[0]
   f.seek(n2*24,1)
   result.append({'id':iid,'name':name,'qvec':rest[:4],'tvec':rest[4:7],'camera_id':rest[7]})
 return result
result={'archive_sha256s':(base/'archives/SHA256SUMS').read_text(),'scenes':{},'split_status':'NOT_FROZEN: master geometry split and exact exposure ledger required','calibration_disclosure':'Source COLMAP reconstruction includes registered images; assess whether target images contribute to supplied camera and point-cloud estimation. Do not label fitting-only without proof.'}
for key,rel in scene_paths.items():
 p=base/'extracted'/rel
 files=list(p.rglob('*')) if p.exists() else []
 sparse=[x for x in files if x.name=='images.bin' and x.parent.name in ('0','sparse')]
 dirs={}
 for q in files:
  if q.is_file() and q.suffix.lower() in ('.jpg','.jpeg','.png'):
   dirs.setdefault(str(q.parent.relative_to(p)),[]).append(q.name)
 model=[]
 for x in sparse:
  points=x.parent/'points3D.bin'; cams=x.parent/'cameras.bin'; registered=images_bin(x)
  model.append({'directory':str(x.parent),'images_bin_sha256':sha(x),'registered_images':registered,'points3D_bin_sha256':sha(points) if points.exists() else None,'point_count':struct.unpack('<Q',points.open('rb').read(8))[0] if points.exists() else None,'cameras_bin_sha256':sha(cams) if cams.exists() else None})
 result['scenes'][key]={'path':str(p),'exists':p.is_dir(),'image_directories':{k:sorted(v) for k,v in sorted(dirs.items())},'colmap_models':model,'renderer_train_view_ids':None,'teacher_context_view_ids':None,'calibration_view_ids':None}
(out/'PROSPECTIVE_INVENTORY.json').write_text(json.dumps(result,indent=2)+'\n')
for k,v in result['scenes'].items(): print(k, 'exists=',v['exists'],'image_dirs=',{x:len(y) for x,y in v['image_directories'].items()},'models=',[(len(x['registered_images']),x['point_count']) for x in v['colmap_models']])
