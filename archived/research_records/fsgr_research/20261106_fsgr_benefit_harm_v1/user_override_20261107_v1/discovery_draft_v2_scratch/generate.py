"""Generate only draft manifest; no scheduler calls or authority."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;C=R.parent/'controls_v2_historical_map'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for capture in ('t02','t04'):
 for seed in (42,43):
  for repeat in (0,1):
   for context in ('off','aligned'):
    for arm in ('N','Z','C00','C10','C11','CS'):
     tag=f'{capture}_s{seed}_r{repeat}_{arm}_{context}'
     rows.append({'index':len(rows),'task_id':tag,'capture':capture,'seed':seed,'repeat':repeat,'arm':arm,'context':context,'prefixdir':f'/scratch/qzf7nj/wriva/fsgr_research/20261101_{capture}_paired_growth_attribution_v1/prefixes/seed{seed}','start_step':1001,'end_step':29999,'output_dir':str(Path('/scratch/qzf7nj/wriva/fsgr_research/20261107_merged_discovery_draft_v2/results')/tag)})
obj={'status':'DRAFT_NOT_RELEASED','scope':'merged B2/B3 discovery, validation only, no reporting-test evaluation','rows':rows,'control_dir':str(C),'control_sha256':{x.name:sha(x) for x in sorted(C.glob('*.py'))},'historical_map_strength':0.25,'teacher_target':'matched_gt_live','concurrency':2,'provenance_warning':'Map-on uses uncentered historical threshold; N and Z map-on strategies need separate explicit integration and checks.'}
p=R/'DRAFT_MATRIX.json'
with p.open('x') as f:json.dump(obj,f,indent=2,sort_keys=True);f.write('\n')
