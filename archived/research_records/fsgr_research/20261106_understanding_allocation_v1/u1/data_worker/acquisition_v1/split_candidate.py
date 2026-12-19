#!/usr/bin/env python3
"""Assess deterministic Paper 1 spatial FPS on pre-existing COLMAP pose metadata.
Output is a non-frozen candidate, not a renderer pack or quality outcome.
"""
import hashlib,importlib.util,json,math,pathlib
here=pathlib.Path(__file__).resolve().parent
original=pathlib.Path('/sfs/gpfs/tardis/home/qzf7nj/nerf/github/jhapl-nerf/wriva_work/scripts/paper1_v2_build_spatial_splits.py')
spec=importlib.util.spec_from_file_location('paper1_v2_build_spatial_splits',original); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
inpath=here/'PROSPECTIVE_INVENTORY.json'; source=json.loads(inpath.read_text())
out={'status':'CANDIDATE_NOT_FROZEN','parent_source':str(original),'parent_source_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'input_sha256':hashlib.sha256(inpath.read_bytes()).hexdigest(),'protocol':'paper1_v2_spatial_fps_1: test=floor(0.10*N), validation=floor(0.05*N), fps on all then remainder, lexicographic ties','warnings':['Supplied COLMAP registration uses target images for camera reconstruction, hence target-assisted calibration. Further upstream exposure unknown.','World-to-camera COLMAP quaternions and translations converted to camera-to-world; no claim of metric scale.','No renderer pack, teacher contexts, scene resolution, fit-input hashes or user-visible split frozen.'],'scenes':{}}
for name,data in source['scenes'].items():
 item={'status':'INVALID_UNTIL_CHECKS_COMPLETE'};out['scenes'][name]=item
 try:
  if not data['exists'] or len(data['colmap_models']) != 1:raise ValueError('expected exactly one binary COLMAP model')
  model=data['colmap_models'][0]; imgs=model['registered_images']; names=[x['name'] for x in imgs]
  if len(imgs)<20 or len(set(names))!=len(names) or len({pathlib.Path(n).name for n in names})!=len(names): raise ValueError('too few or duplicate identities')
  image_sets=[set(fs) for fs in data['image_directories'].values()]
  if not image_sets or not any(set(names)<=s for s in image_sets):raise ValueError('no image directory contains every registered filename')
  frames=[]; maxerr=0
  for v in imgs:
   q=v['qvec']; t=v['tvec']
   if not all(map(math.isfinite,q+t)):raise ValueError('non-finite pose')
   norm=math.sqrt(sum(x*x for x in q)); maxerr=max(maxerr,abs(norm-1))
   if abs(norm-1)>1e-4:raise ValueError('non-unit quaternion')
   w,x,y,z=(u/norm for u in q)
   r=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
   rt=[[r[j][i] for j in range(3)] for i in range(3)]
   center=[-sum(rt[i][j]*t[j] for j in range(3)) for i in range(3)]
   frames.append({'file_path':v['name'],'transform_matrix':[rt[i]+[center[i]] for i in range(3)]+[[0,0,0,1]]})
  frames.sort(key=mod.identity)
  n=len(frames); nt=max(1,math.floor(n*.1)); nv=max(1,math.floor(n*.05))
  order,d=mod.fps_order(frames); tests={frames[i]['file_path'] for i in order[:nt]}
  remain=[f for f in frames if f['file_path'] not in tests]; order2,d2=mod.fps_order(remain); vals={remain[i]['file_path'] for i in order2[:nv]}; train={f['file_path'] for f in remain}-vals
  assert len(tests)==nt and len(vals)==nv and not(tests&vals or tests&train or vals&train) and len(tests|vals|train)==n
  order_again,_=mod.fps_order(frames); assert order_again==order
  item.update(status='VALID_METADATA_CANDIDATE',N=n,training=sorted(train),validation=sorted(vals),test=sorted(tests),source_model=model['directory'],source_images_sha256=model['images_bin_sha256'],point_count=model['point_count'],colmap_quaternion_max_norm_error=maxerr,all_center_diameter_colmap_units=d,remainder_center_diameter_colmap_units=d2,registered_filenames_all_present=True,test_fps_deterministic_second_run=True)
 except (ValueError,AssertionError,KeyError,IndexError) as e:item.update(status='INVALID',reason=str(e))
(here/'SPLIT_CANDIDATES.json').write_text(json.dumps(out,indent=2)+'\n')
for s,v in out['scenes'].items(): print(s,v['status'],v.get('N'), len(v.get('training',[])),len(v.get('validation',[])),len(v.get('test',[])),v.get('reason',''))
