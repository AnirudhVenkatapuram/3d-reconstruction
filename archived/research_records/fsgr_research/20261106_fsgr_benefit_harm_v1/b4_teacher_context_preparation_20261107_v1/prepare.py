"""Build fixed train-only context identities; no images or teacher execution."""
import contextlib,hashlib,io,json,os
from pathlib import Path
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParserConfig
from candidate_parser import FixedSplitParser
from discovery_context_source import context_membership
R=Path(__file__).resolve().parent;BASE=R.parent
splits=BASE/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json';audit=BASE/'b4_scene_prefix_preparation_20261107_v2/AUDIT_RESULT.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
if sha(splits)!='c17449619833cba8149e582886313affd49b49a00ed461c35fb5266ed2ac601e':raise RuntimeError('fixed split changed')
s=json.loads(splits.read_text());a=json.loads(audit.read_text())
if a['status']!='PASS_ALL_SIX_LOADER_DIMENSIONS_ONLY':raise RuntimeError('loader audit incomplete')
out={'status':'CANDIDATE_CONTEXT_IDENTITIES_NO_TEACHER_OR_B4_RELEASE','selection':'same four pose-spread anchors and target-first context rule as discovery','source_sha256':sha(R/'discovery_context_source.py'),'fixed_splits_sha256':sha(splits),'scene_audit_sha256':sha(audit),'scenes':{},'calibration_exposure':'supplied all-view SfM, including targets','teacher_exposure':'candidate context images from training split only'}
for name in sorted(s['scenes']):
 split=s['scenes'][name];x=a['scenes'][name];FixedSplitParser.candidate=split
 cfg=ColmapDataParserConfig(data=Path(x['data_root']),colmap_path=Path('sparse/0'),images_path=Path('images'),downscale_factor=x['downscale_factor'],eval_mode='all',orientation_method='none',center_method='none',auto_scale_poses=False,assume_colmap_world_coordinate_convention=False,load_3D_points=True);cfg._target=FixedSplitParser
 with contextlib.redirect_stdout(io.StringIO()):parsed=cfg.setup().get_dataparser_outputs(split='train')
 names=[p.name for p in parsed.image_filenames]
 if set(names)!=set(split['training']) or len(names)!=len(set(names)):raise RuntimeError('training filename mismatch')
 stems=[p.stem for p in parsed.image_filenames]
 if len(stems)!=len(set(stems)):raise RuntimeError('nonunique cache stems')
 frames=[]
 for i,p in enumerate(parsed.image_filenames):frames.append({'file_path':p.name,'transform_matrix':parsed.cameras.camera_to_worlds[i].tolist()+[[0.,0.,0.,1.]]})
 contexts,anchors=context_membership({'train_filenames':names,'frames':frames})
 train=set(stems);held={Path(p).stem for p in split['validation']+split['test']}
 if set(contexts)!=train or train&held or any(len(set(v))!=4 or v[0]!=k or not set(v)<=train for k,v in contexts.items()):raise RuntimeError('nontraining context')
 out['scenes'][name]={'train_count':len(train),'held_out_count':len(held),'anchors':anchors,'contexts':contexts,'actual_teacher_executed':False};print(name,'contexts',len(contexts),'anchors',anchors,flush=True)
with (R/'CONTEXT_CANDIDATES.json').open('x') as f:json.dump(out,f,sort_keys=True,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
