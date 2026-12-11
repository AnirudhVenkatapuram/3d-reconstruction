"""Training-only prior self-consistency in supplied WRIVA cameras; no GT geometry."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
from PIL import Image

p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
spec=json.loads((args.study/'spec.json').read_text());cache=Path(spec['geometry_cache_dir']);index=json.loads((cache/'index.json').read_text());pack=Path(spec['pack']);t=json.loads((pack/'transforms.json').read_text());frames={Path(f['file_path']).stem:dict(t,**f) for f in t['frames']}
expected={Path(name).stem for name in t['train_filenames']};assert set(index['entries'])==expected
if args.output.exists():raise RuntimeError('Preserve existing probe')
args.output.mkdir(parents=True)
sys.path.insert(0,str(args.study/'source/python'));from fsgr.research.depth_geometry import backproject_wriva
stems=sorted(expected);centers=np.array([frames[s]['transform_matrix'] for s in stems])[:,:3,3];depths={};masks={}
for stem in stems:
 entry=index['entries'][stem];path=cache/entry['npz'];assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
 with np.load(path) as data:depths[stem]=data['depth'].astype(np.float64);masks[stem]=data['mask'].astype(bool)
rows=[];xyzs=[];colors=[];rng=np.random.default_rng(42)
for i,stem in enumerate(stems):
 frame=frames[stem];depth=depths[stem];mask=masks[stem];height,width=depth.shape
 flat=np.flatnonzero(mask);chosen=rng.choice(flat,min(1024,len(flat)),replace=False);v,u=np.unravel_index(chosen,depth.shape)
 f=dict(frame)
 for key in ['fl_x','cx']:f[key]=frame[key]*width/frame['w']
 for key in ['fl_y','cy']:f[key]=frame[key]*height/frame['h']
 xyz=backproject_wriva(np.column_stack((u+.5,v+.5)),depth[v,u],f)
 nearest=np.argsort(np.linalg.norm(centers-centers[i],axis=-1))[1:5];counts=np.zeros(len(xyz),int);good5=np.zeros_like(counts);good10=np.zeros_like(counts);residuals=[]
 for j in nearest:
  other=stems[j];other_f=frames[other];pose=np.array(other_f['transform_matrix']);rotation=pose[:3,:3]@np.diag([1.,-1.,-1.]);local=(xyz-pose[:3,3])@rotation;z=local[:,2];safe=np.maximum(z,1e-12)
  a=np.rint((other_f['fl_x']*local[:,0]/safe+other_f['cx'])*width/other_f['w']-.5).astype(int)
  b=np.rint((other_f['fl_y']*local[:,1]/safe+other_f['cy'])*height/other_f['h']-.5).astype(int)
  valid=(z>.01)&(a>=0)&(a<width)&(b>=0)&(b<height);ids=np.flatnonzero(valid);ids=ids[masks[other][b[ids],a[ids]]]
  gt=depths[other][b[ids],a[ids]];error=np.abs(z[ids]-gt)/np.maximum(z[ids],gt);counts[ids]+=1;good5[ids]+=error<=.05;good10[ids]+=error<=.10;residuals.extend(error.tolist())
 retain=good10>=2
 rgb=np.array(Image.open(pack/index['entries'][stem]['image']).convert('RGB').resize((width,height),Image.Resampling.BILINEAR))[v,u]
 xyzs.append(xyz[retain]);colors.append(rgb[retain]);rows.append(dict(stem=stem,sampled=len(xyz),neighbor_stems=[stems[j] for j in nearest],
  comparisons=len(residuals),median_relative_depth_error=float(np.median(residuals)) if residuals else None,
  fraction_supported_two_neighbors_5_percent=float((good5>=2).mean()),fraction_supported_two_neighbors_10_percent=float(retain.mean())))
xyz=np.concatenate(xyzs).astype(np.float32);rgb=np.concatenate(colors).astype(np.uint8);np.savez_compressed(args.output/'consistent_training_points.npz',xyz=xyz,rgb=rgb)
select=rng.choice(len(xyz),min(20000,len(xyz)),replace=False)
with (args.output/'consistent_training_points.ply').open('w') as stream:
 stream.write('ply\nformat ascii 1.0\nelement vertex '+str(len(select))+'\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
 for a,b in zip(xyz[select],rgb[select]):stream.write(' '.join(map(str,[*a,*b]))+'\n')
result=dict(scope='Training-only cross-view prior self-consistency, not ground-truth depth or reconstruction accuracy.',protocol=spec['protocol'],training_images=len(stems),training_only=True,reporting_test_scored=False,
 depth_cache_index_sha256=hashlib.sha256((cache/'index.json').read_bytes()).hexdigest(),sampled_per_image=1024,nearest_training_neighbors=4,kept_points=len(xyz),
 selected_point_cloud_rule='At least two of the four nearest training cameras must have a trusted projected depth within10% relative error. This is a training-prior diagnostic, not a tuned quality threshold.',
 per_image=rows,mean_fraction_supported_two_neighbors_5_percent=float(np.mean([r['fraction_supported_two_neighbors_5_percent'] for r in rows])),
 mean_fraction_supported_two_neighbors_10_percent=float(np.mean([r['fraction_supported_two_neighbors_10_percent'] for r in rows])))
(args.output/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(spec['protocol'],len(xyz),result['mean_fraction_supported_two_neighbors_10_percent'])
