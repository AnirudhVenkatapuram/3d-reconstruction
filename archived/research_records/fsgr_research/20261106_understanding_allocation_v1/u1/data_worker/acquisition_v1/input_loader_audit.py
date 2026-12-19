#!/home/qzf7nj/.conda/envs/ns2/bin/python
import hashlib,json,pathlib,collections,traceback,contextlib,io
from PIL import Image
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
here=pathlib.Path(__file__).resolve().parent
inventory=json.loads((here/'PROSPECTIVE_INVENTORY.json').read_text()); candidates=json.loads((here/'SPLIT_CANDIDATES.json').read_text())
result={'scope':'Image file bytes and header dimensions; unmodified Nerfstudio ColmapDataParser metadata and initial 3D points; no rendering, training, or image quality review.','parser_config':{'images_path':'images','colmap_path':'sparse/0','downscale_factor':1,'eval_mode':'all','orientation_method':'none','center_method':'none','auto_scale_poses':False,'assume_colmap_world_coordinate_convention':False,'load_3D_points':True},'limitations':['eval_mode=all is solely a metadata smoke test; it is not the proposed held-out protocol. Native interval split does not implement the candidate masks.','Actual image resolution, preprocessing and custom loader with pinned masks remain to be specified and tested.','Source SfM registers every image including candidate held-out views, so their RGB is used in camera registration; sparse model points are from supplied reconstruction, exact upstream construction is not independently reproduced.'], 'scenes':{}}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
for key,scene in inventory['scenes'].items():
 row={'images':{},'status':'INCOMPLETE'}; result['scenes'][key]=row
 try:
  scene_path=pathlib.Path(scene['path']); registered={i['name'] for i in scene['colmap_models'][0]['registered_images']}; c=candidates['scenes'][key]
  if c['status']!='VALID_METADATA_CANDIDATE':raise ValueError('invalid geometry split candidate')
  for folder,names in scene['image_directories'].items():
   paths={}; dim=collections.Counter()
   for name in names:
    path=scene_path/folder/name
    with Image.open(path) as image: size=list(image.size);mode=image.mode;fmt=image.format
    dim[(size[0],size[1],mode,fmt)]+=1
    paths[name]={'sha256':digest(path),'dimensions':size,'mode':mode,'format':fmt,'size_bytes':path.stat().st_size}
   row['images'][folder]={'registered_names_match':set(names)==registered,'dimensions_summary':[{'width':k[0],'height':k[1],'mode':k[2],'format':k[3],'count':n} for k,n in dim.items()],'files':paths}
  cfg=ColmapDataParserConfig(data=scene_path,colmap_path=pathlib.Path('sparse/0'),images_path=pathlib.Path('images'),downscale_factor=1,eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True)
  with contextlib.redirect_stdout(io.StringIO()): o=cfg.setup().get_dataparser_outputs(split='train')
  actual={p.name for p in o.image_filenames}; xyz=o.metadata['points3D_xyz']
  row['native_parser']={'ok':True,'registered_names_match':actual==registered,'count':len(actual),'points_count':int(xyz.shape[0]),'expected_points_count':scene['colmap_models'][0]['point_count'],'camera_count':int(o.cameras.size),'image_files_exist':all(p.exists() for p in o.image_filenames)}
  row['status']='PASS' if all(x['registered_names_match'] for x in row['images'].values()) and actual==registered and xyz.shape[0]==scene['colmap_models'][0]['point_count'] and all(p.exists() for p in o.image_filenames) else 'FAIL_CHECK'
 except Exception as e:row.update(status='ERROR',error=repr(e),traceback=traceback.format_exc())
 print(key,row['status'],row.get('native_parser',{}),flush=True)
(here/'INPUT_LOADER_AUDIT.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
