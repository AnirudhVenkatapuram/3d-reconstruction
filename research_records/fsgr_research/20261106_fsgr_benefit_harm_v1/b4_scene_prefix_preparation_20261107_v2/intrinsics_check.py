"""Independently compare parser intrinsics with scale-only reference."""
import contextlib,io,json,math,os
from pathlib import Path
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
from candidate_parser import FixedSplitParser
R=Path(__file__).resolve().parent;BASE=R.parent;split=json.loads((BASE/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json').read_text());inventory=json.loads((BASE.parent/'20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/PROSPECTIVE_INVENTORY.json').read_text());scaling=json.loads((BASE.parent/'20261106_understanding_allocation_v1/u1/data_worker/acquisition_v1/CAMERA_SCALE_PROBE.json').read_text());result={}
for name in sorted(split['scenes']):
 root=Path(scaling['scenes'][name]['path']) if name in scaling['scenes'] else Path(inventory['scenes'][name]['path']);d=4 if name.startswith('mip360_') else 1;FixedSplitParser.candidate=split['scenes'][name]
 def parse(downscale):
  c=ColmapDataParserConfig(data=root,colmap_path=Path('sparse/0'),images_path=Path('images'),downscale_factor=downscale,eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=False);c._target=FixedSplitParser
  with contextlib.redirect_stdout(io.StringIO()):return c.setup().get_dataparser_outputs(split='train')
 base=parse(1);actual=parse(d);by={p.name:i for i,p in enumerate(base.image_filenames)};maximum=0.
 for i,path in enumerate(actual.image_filenames):
  j=by[path.name];w0,h0=int(base.cameras.width[j]),int(base.cameras.height[j]);w,h=int(actual.cameras.width[i]),int(actual.cameras.height[i]);
  for field,scale in (('fx',w/w0),('cx',w/w0),('fy',h/h0),('cy',h/h0)):
   observed=float(getattr(actual.cameras,field)[i]);want=float(getattr(base.cameras,field)[j])*scale;maximum=max(maximum,abs(observed-want))
 if maximum>0.001:raise RuntimeError(name+' camera scale exceeds 0.001 px '+str(maximum))
 result[name]={'max_intrinsics_abs_error_px':maximum,'train_cameras_checked':len(actual.image_filenames),'downscale_factor':d,'status':'PASS_PROPORTIONAL_SCALING'}
 print(name,result[name],flush=True)
with (R/'INTRINSICS_RESULT.json').open('x') as f:json.dump({'status':'PASS_ALL_SIX','scenes':result,'limitations':['agreement with declared scale convention is not proof of upstream resize/crop provenance','test inspects cameras, not reprojection accuracy'],'job_id':os.environ.get('SLURM_JOB_ID')},f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
