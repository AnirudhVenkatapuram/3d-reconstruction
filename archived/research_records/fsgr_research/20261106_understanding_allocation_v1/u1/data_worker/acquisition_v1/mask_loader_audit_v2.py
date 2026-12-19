#!/home/qzf7nj/.conda/envs/ns2/bin/python
"""Smoke-test slicing true Nerfstudio outputs using candidate IDs; no dataset images read."""
import pathlib,json,hashlib,dataclasses,contextlib,io,traceback
import torch
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
here=pathlib.Path(__file__).resolve().parent
inventory=json.loads((here/'PROSPECTIVE_INVENTORY.json').read_text()); candidates=json.loads((here/'SPLIT_CANDIDATES.json').read_text()); rows={}
for name,scene in inventory['scenes'].items():
 row={'status':'ERROR'};rows[name]=row
 try:
  candidate=candidates['scenes'][name]; assert candidate['status']=='VALID_METADATA_CANDIDATE'
  cfg=ColmapDataParserConfig(data=pathlib.Path(scene['path']),colmap_path=pathlib.Path('sparse/0'),downscale_factor=1,eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True)
  with contextlib.redirect_stdout(io.StringIO()): outputs=cfg.setup().get_dataparser_outputs(split='train')
  ids=[p.name for p in outputs.image_filenames]; by_id={x:i for i,x in enumerate(ids)}; assert len(ids)==len(by_id)
  subsets={}; sets=[]
  for section in ('training','validation','test'):
   expected=candidate[section]; indices=[by_id[x] for x in expected]; indices.sort()
   split=dataclasses.replace(outputs,image_filenames=[outputs.image_filenames[i] for i in indices],cameras=outputs.cameras[torch.tensor(indices,dtype=torch.long)]); got=[x.name for x in split.image_filenames]
   assert set(got)==set(expected) and len(got)==len(expected) and split.cameras.size==len(expected)
   assert split.metadata['points3D_xyz'].shape==outputs.metadata['points3D_xyz'].shape
   subsets[section]={'count':len(got),'ids':got,'camera_count':split.cameras.size,'point_count':int(split.metadata['points3D_xyz'].shape[0])};sets.append(set(got))
  assert len(set.union(*sets))==len(ids) and all(not sets[i]&sets[j] for i in range(3) for j in range(i))
  row.update(status='PASS_PROTOTYPE',splits=subsets,note='Metadata slicing prototype only; actual training data manager integration and teacher context are not tested. All split outputs retain supplied SfM cloud from reconstruction with candidate test views registered.')
 except Exception as e:row.update(error=repr(e),traceback=traceback.format_exc())
 print(name,row['status'],row.get('error',''),flush=True)
out={'status':'PROVISIONAL_MASK_SLICING_PROTOTYPE','candidate_sha256':hashlib.sha256((here/'SPLIT_CANDIDATES.json').read_bytes()).hexdigest(),'limitations':['Original parser eval_mode=all is used only to obtain metadata; prototype slicing is not integrated in the training harness.','Supplied 3D points and camera registration are target-assisted for proposed held-out views; renderer fitting and teacher context must separately enforce training IDs.','No RGB images rendered, evaluated or fitted.'], 'scenes':rows}
(here/'MASK_LOADER_AUDIT_v2.json').write_text(json.dumps(out,indent=2)+'\n')
