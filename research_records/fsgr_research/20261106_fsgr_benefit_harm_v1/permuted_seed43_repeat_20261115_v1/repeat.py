import sys
from pathlib import Path
sys.path.insert(0,'/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/attention_full_20261110_v1')
import full_worker as f
for index in (9,13):
 row=f.M["rows"][index]
 row["output_dir"]="/scratch/qzf7nj/wriva/fsgr_research/20261115_permuted_seed43_repeat_v1/"+row["task_id"]
f.main()
