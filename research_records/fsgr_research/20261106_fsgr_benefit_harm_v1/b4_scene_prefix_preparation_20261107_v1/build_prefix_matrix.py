import json
from pathlib import Path
R=Path(__file__).resolve().parent;split=json.loads((R.parent/'b1_master_20261107_v2/CONFIRMATION_SPLIT_IDENTITIES.json').read_text());rows=[]
for scene in sorted(split['scenes']):
 for seed in (42,43):
  tag=f'{scene}_s{seed}';rows.append({'index':len(rows),'scene':scene,'seed':seed,'start_step':0,'end_step':1000,'output_dir':f'/scratch/qzf7nj/wriva/fsgr_research/20261107_b4_prefix_candidate_v1/{tag}'})
with (R/'PREFIX_DRAFT_MATRIX.json').open('x') as f:json.dump({'status':'DRAFT_NOT_RELEASED','prefix_type':'native Splatfacto, target-assisted supplied SfM points','scene_resolution':'MIP360 images_4; other scenes images; provisional','rows':rows},f,indent=2,sort_keys=True);f.write('\n')
