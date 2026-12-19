#!/home/qzf7nj/.conda/envs/ns2/bin/python
"""No-fit candidate for actual FullImageDatamanager: no RGB decoded or sampled."""
import contextlib,dataclasses,hashlib,io,json,pathlib,traceback
import torch
from PIL import Image
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParser,ColmapDataParserConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig
p=pathlib.Path(__file__).resolve().parent
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
locks={'SPLIT_CANDIDATES.json':'c17449619833cba8149e582886313affd49b49a00ed461c35fb5266ed2ac601e','PROSPECTIVE_INVENTORY.json':'f169a5aef890f9af05a6a6067ad05836c1b6c8d219a64b2e76f2c606bff19474','INPUT_LOADER_AUDIT.json':'d1465f16981d750b22d75863b3e1f93314bce73af4d60eb1b92425d27bac279f','CAMERA_SCALE_PROBE.json':'5b2ef55789772e756df9688002c386cfe716bfab12b6834190c4cb0b2ecb04c1'}
for name,expected in locks.items():
 if sha(p/name)!=expected:raise ValueError('Input hash mismatch: '+name)
inv=json.loads((p/'PROSPECTIVE_INVENTORY.json').read_text()); masks=json.loads((p/'SPLIT_CANDIDATES.json').read_text()); cam=json.loads((p/'CAMERA_SCALE_PROBE.json').read_text()); audit=json.loads((p/'INPUT_LOADER_AUDIT.json').read_text())
class CandidateParser(ColmapDataParser):
 candidate=None
 def _generate_dataparser_outputs(self,split='train',**kwargs):
  section={'train':'training','val':'validation','test':'test'}[split]
  out=super()._generate_dataparser_outputs(split='train',**kwargs)
  wanted=set(self.candidate[section]); ids=[x.name for x in out.image_filenames]
  assert len(set(ids))==len(ids) and wanted<=set(ids)
  indices=[i for i,x in enumerate(ids) if x in wanted]
  return dataclasses.replace(out,image_filenames=[out.image_filenames[i] for i in indices],cameras=out.cameras[torch.tensor(indices,dtype=torch.long)])
def no_images(*args,**kwargs):raise RuntimeError('Image decoding prohibited by this no-fit metadata probe')
Image.open=no_images
result={'status':'PROVISIONAL_NO_FIT_CANDIDATE','input_sha256':locks,'resolution_policy':'native source images, downscale_factor=1 and camera_res_scale_factor=1.0 for every scene; predetermined solely for no-fit CPU metadata probe','limitations':['Candidate parser and masks are not a released fitting recipe.','This probe does not access RGB batches, train, extract teachers, test GPU correctness or check renderer quality.','All-view supplied SfM points and camera registration are target-assisted.','Upstream resize pixel origin for corrected Tanks & Temples cameras is unknown.'],'scenes':{}}
for name,scene in inv['scenes'].items():
 row={'status':'ERROR'};result['scenes'][name]=row
 try:
  is_corrected=name in cam['scenes']; root=pathlib.Path(cam['scenes'][name]['path']) if is_corrected else pathlib.Path(scene['path']);expected_cam=cam['scenes'][name]['derived_cameras_sha256'] if is_corrected else scene['colmap_models'][0]['cameras_bin_sha256']
  assert sha(root/'sparse/0/cameras.bin')==expected_cam
  assert sha(root/'sparse/0/images.bin')==scene['colmap_models'][0]['images_bin_sha256']
  assert sha(root/'sparse/0/points3D.bin')==scene['colmap_models'][0]['points3D_bin_sha256']
  CandidateParser.candidate=masks['scenes'][name]
  counts={}
  for mode in ('val','test'):
   pc=ColmapDataParserConfig(data=root,colmap_path=pathlib.Path('sparse/0'),images_path=pathlib.Path('images'),downscale_factor=1,eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True);pc._target=CandidateParser
   dc=FullImageDatamanagerConfig(dataparser=pc,cache_images='cpu',cache_images_type='uint8',camera_res_scale_factor=1.0)
   with contextlib.redirect_stdout(io.StringIO()):manager=dc.setup(device='cpu',test_mode=mode)
   for section,ds in (('training',manager.train_dataset),({'val':'validation','test':'test'}[mode],manager.eval_dataset)):
    filenames=[x.name for x in ds._dataparser_outputs.image_filenames]; expected=masks['scenes'][name][section]; assert len(filenames)==len(expected) and set(filenames)==set(expected) and len(filenames)==len(set(filenames));assert ds.cameras.size==len(expected)
    for i,file in enumerate(filenames):
     dimensions=audit['scenes'][name]['images']['images']['files'][file]['dimensions']; assert (int(ds.cameras.width[i]),int(ds.cameras.height[i]))==tuple(dimensions)
    counts[section]=len(filenames)
   assert 'cached_train' not in manager.__dict__ and 'cached_eval' not in manager.__dict__
   assert len(manager.train_unseen_cameras)==counts['training'] and len(manager.eval_unseen_cameras)==counts[{'val':'validation','test':'test'}[mode]]
   assert int(manager.train_dataset.metadata['points3D_xyz'].shape[0])==scene['colmap_models'][0]['point_count']
  row.update(status='PASS_NO_FIT',counts=counts,source_path=str(root),corrected_camera=is_corrected,camera_sha256=expected_cam,initial_points=scene['colmap_models'][0]['point_count'])
 except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc())
 print(name,row['status'],row.get('error',''),flush=True)
(p/'DATAMANAGER_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')
