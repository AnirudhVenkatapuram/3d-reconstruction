"""CPU loader/dimension and fixed-split audit; no model fitting or metrics."""
import contextlib,hashlib,io,json,os,traceback
from pathlib import Path
import torch
from PIL import Image
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig
from candidate_parser import FixedSplitParser
R=Path(__file__).resolve().parent;BASE=R.parent
A=BASE.parent/'20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1'
S=BASE/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
if sha(S)!='c17449619833cba8149e582886313affd49b49a00ed461c35fb5266ed2ac601e':raise RuntimeError('split lock mismatch')
inv=json.loads((A/'PROSPECTIVE_INVENTORY.json').read_text());splits=json.loads(S.read_text());scale=json.loads((A/'CAMERA_SCALE_PROBE.json').read_text());rows={}
for name,scene in inv['scenes'].items():
 row={'status':'FAIL'};rows[name]=row
 try:
  corrected=name in scale['scenes'];root=Path(scale['scenes'][name]['path']) if corrected else Path(scene['path']);model=scene['colmap_models'][0]
  expect_camera=scale['scenes'][name]['derived_cameras_sha256'] if corrected else model['cameras_bin_sha256']
  checks={'cameras.bin':expect_camera,'images.bin':model['images_bin_sha256'],'points3D.bin':model['points3D_bin_sha256']}
  for file,expected in checks.items():
   if sha(root/'sparse/0'/file)!=expected:raise RuntimeError('COLMAP source hash mismatch '+file)
  FixedSplitParser.candidate=splits['scenes'][name]
  downscale=4 if name.startswith('mip360_') else 1
  cfg=ColmapDataParserConfig(data=root,colmap_path=Path('sparse/0'),images_path=Path('images'),downscale_factor=downscale,eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True);cfg._target=FixedSplitParser
  dc=FullImageDatamanagerConfig(dataparser=cfg,cache_images='cpu',cache_images_type='uint8',camera_res_scale_factor=1.)
  counts={};dims={};sample={};pointcount=None;maskcounts={}
  for mode in ('val','test'):
   with contextlib.redirect_stdout(io.StringIO()):dm=dc.setup(device='cpu',test_mode=mode)
   for section,ds in (('training',dm.train_dataset),({'val':'validation','test':'test'}[mode],dm.eval_dataset)):
    names=[p.name for p in ds.image_filenames];expected=splits['scenes'][name][section]
    if len(names)!=len(expected) or set(names)!=set(expected) or len(names)!=len(set(names)):raise RuntimeError('split coverage mismatch '+section)
    maskcounts[section]=0 if ds._dataparser_outputs.mask_filenames is None else len(ds._dataparser_outputs.mask_filenames)
    shapes={}
    for i,path in enumerate(ds.image_filenames):
     with Image.open(path) as im:w,h=im.size;im.verify()
     cw,ch=int(ds.cameras.width[i]),int(ds.cameras.height[i]);shapes[(w,h)]=shapes.get((w,h),0)+1
     if (w,h)!=(cw,ch):raise RuntimeError('camera/image mismatch %s %s != %s'%(path,(cw,ch),(w,h)))
    data=ds.get_data(0);h,w=data['image'].shape[:2]
    if (w,h)!=(int(ds.cameras.width[0]),int(ds.cameras.height[0])):raise RuntimeError('decoded image/camera mismatch')
    counts[section]=len(names);dims[section]=[{'width':x,'height':y,'count':n} for (x,y),n in sorted(shapes.items())];sample[section]={'file':names[0],'shape':list(data['image'].shape),'keys':sorted(data.keys())}
    pointcount=int(ds.metadata['points3D_xyz'].shape[0])
  if pointcount!=model['point_count']:raise RuntimeError('point count mismatch')
  row.update(status='PASS_LOADER_DIMENSIONS_NOT_SCIENTIFIC_RELEASE',counts=counts,dimensions=dims,decoded_samples=sample,mask_file_counts=maskcounts,points=pointcount,downscale_factor=downscale,data_root=str(root),camera_sha256=expect_camera,source_calibration='target-assisted supplied all-view SfM; point-cloud provenance not independently reproduced')
 except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc())
 print(name,row['status'],row.get('error',''),flush=True)
status='PASS_ALL_SIX_LOADER_DIMENSIONS_ONLY' if len(rows)==6 and all(v['status'].startswith('PASS') for v in rows.values()) else 'FAIL_OR_GAP'
obj={'status':status,'scenes':rows,'split_sha256':sha(S),'limitations':['training has not run','teacher context and GPU renderer unverified','all-view SfM registration and points are target-assisted','train/truck upstream resize/crop and pixel origin unknown','image header verification and one decoded sample per split, not a full content hash'],'job_id':os.environ.get('SLURM_JOB_ID')}
with (R/'AUDIT_RESULT.json').open('x') as f:json.dump(obj,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
if status!='PASS_ALL_SIX_LOADER_DIMENSIONS_ONLY':raise SystemExit(1)
