#!/home/qzf7nj/.conda/envs/ns2/bin/python
"""Create versioned metadata-only PINHOLE probes. No fitting or scene outcomes."""
import pathlib,json,hashlib,os,contextlib,io,traceback
import numpy as np
from nerfstudio.data.utils.colmap_parsing_utils import read_cameras_binary,write_cameras_binary
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
root=pathlib.Path(__file__).resolve().parent
inv=json.loads((root/'PROSPECTIVE_INVENTORY.json').read_text()); audit=json.loads((root/'INPUT_LOADER_AUDIT.json').read_text())
result={'status':'PROSPECTIVE_PROBE_NOT_RELEASED','rule':'for uncorrected PINHOLE camera width W,height H and common target dimensions w,h: sx=w/W,sy=h/H; fx,cx *= sx; fy,cy *= sy; width=w,height=h; no image resampling; zero-origin linear-coordinate convention','qualification':'This pins a scale-only convention. Actual image-resize origin/filter provenance is unknown; half-pixel convention differs by at most 0.5*abs(1-s) pixels in principal point. No claim image generation convention is known. Quality was not inspected.','scenes':{}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for key in ('tanks_temples_train','tanks_temples_truck'):
 row={'status':'ERROR'};result['scenes'][key]=row
 try:
  source=pathlib.Path(inv['scenes'][key]['path']);model=source/'sparse/0';cams=read_cameras_binary(str(model/'cameras.bin')); scene_images=audit['scenes'][key]['images']['images']['files']; registered=inv['scenes'][key]['colmap_models'][0]['registered_images'];
  target=root/'camera_scale_probe_v1'/key; target.mkdir(parents=True,exist_ok=False);(target/'sparse/0').mkdir(parents=True);(target/'images').symlink_to(source/'images',target_is_directory=True)
  for f in ('images.bin','points3D.bin'):(target/'sparse/0'/f).symlink_to(model/f)
  new={}; camera_receipts=[]
  for camera_id,cam in cams.items():
   assigned=[v['name'] for v in registered if v['camera_id']==camera_id]; dims={tuple(scene_images[n]['dimensions']) for n in assigned}
   if cam.model!='PINHOLE' or len(dims)!=1:raise ValueError('expected PINHOLE and one target size per camera')
   w,h=next(iter(dims)); sx=w/cam.width;sy=h/cam.height
   old=cam.params; vals=np.array([old[0]*sx,old[1]*sy,old[2]*sx,old[3]*sy]);new[camera_id]=cam._replace(width=w,height=h,params=vals)
   for X,Y in [(-1,-1),(0,0),(.5,.75),(1,1)]:
    assert abs((vals[0]*X+vals[2])-sx*(old[0]*X+old[2]))<1e-9
    assert abs((vals[1]*Y+vals[3])-sy*(old[1]*Y+old[3]))<1e-9
   camera_receipts.append({'camera_id':camera_id,'source_width':cam.width,'source_height':cam.height,'target_width':w,'target_height':h,'source_parameters':old.tolist(),'derived_parameters':vals.tolist(),'sx':sx,'sy':sy,'half_pixel_difference_abs':[abs(.5*(sx-1)),abs(.5*(sy-1))],'registered_views':len(assigned)})
  write_cameras_binary(new,str(target/'sparse/0/cameras.bin'));reread=read_cameras_binary(str(target/'sparse/0/cameras.bin'))
  for cid,cam in new.items():assert reread[cid].width==cam.width and reread[cid].height==cam.height and np.array_equal(reread[cid].params,cam.params)
  cfg=ColmapDataParserConfig(data=target,colmap_path=pathlib.Path('sparse/0'),downscale_factor=1,eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True)
  with contextlib.redirect_stdout(io.StringIO()):o=cfg.setup().get_dataparser_outputs(split='train')
  for i,path in enumerate(o.image_filenames):
   orig=next(v for v in registered if v['name']==path.name); c=new[orig['camera_id']]; camera=o.cameras
   assert int(camera.width[i])==c.width and int(camera.height[i])==c.height
   for got,want in zip((camera.fx[i],camera.fy[i],camera.cx[i],camera.cy[i]),c.params):assert abs(float(got)-want)<0.0002
  row.update(status='PASS_METADATA_PROBE',source_cameras_sha256=sha(model/'cameras.bin'),derived_cameras_sha256=sha(target/'sparse/0/cameras.bin'),path=str(target),cameras=camera_receipts,parser_registered_images=len(o.image_filenames),parser_point_count=int(o.metadata['points3D_xyz'].shape[0]),source_images_and_points_symlinked=True)
 except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc())
 print(key,row['status'],row.get('error',''),flush=True)
(root/'CAMERA_SCALE_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')
