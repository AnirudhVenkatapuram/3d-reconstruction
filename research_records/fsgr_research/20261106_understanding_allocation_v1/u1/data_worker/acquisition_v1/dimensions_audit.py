#!/home/qzf7nj/.conda/envs/ns2/bin/python
import pathlib,json,hashlib,collections
from nerfstudio.data.utils.colmap_parsing_utils import read_cameras_binary
p=pathlib.Path(__file__).resolve().parent; inventory=json.loads((p/'PROSPECTIVE_INVENTORY.json').read_text()); audit=json.loads((p/'INPUT_LOADER_AUDIT.json').read_text()); result={'input_loader_audit_sha256':hashlib.sha256((p/'INPUT_LOADER_AUDIT.json').read_bytes()).hexdigest(),'scenes':{}}
for s,scene in inventory['scenes'].items():
 row={'status':'PASS','folders':{}};result['scenes'][s]=row
 try:
  model=scene['colmap_models'][0];cams=read_cameras_binary(str(pathlib.Path(model['directory'])/'cameras.bin')); byname={x['name']:x for x in model['registered_images']}
  for folder,data in audit['scenes'][s]['images'].items():
   factor=1 if folder=='images' else int(folder.split('_')[-1]); discrepancies=[]
   for name,info in data['files'].items():
    cam=cams[byname[name]['camera_id']]; w,h=info['dimensions']; allowed={(cam.width//factor,cam.height//factor),((cam.width+factor//2)//factor,(cam.height+factor//2)//factor)}
    if (w,h) not in allowed:discrepancies.append({'name':name,'actual':[w,h],'camera_dimensions':[cam.width,cam.height],'factor':factor})
   row['folders'][folder]={'factor':factor,'checked':len(data['files']),'mismatch_count':len(discrepancies),'mismatches':discrepancies}
   if discrepancies:row['status']='FAIL_DIMENSIONS'
 except Exception as e:row.update(status='ERROR',error=repr(e))
 print(s,row['status'],{k:v['mismatch_count'] for k,v in row['folders'].items()},flush=True)
(p/'DIMENSIONS_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
