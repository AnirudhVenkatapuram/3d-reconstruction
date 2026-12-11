import sys,json
from pathlib import Path
sys.path.insert(0,'/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/user_override_20261107_v1/discovery_core44_v1/merged_candidate_v2')
import worker as w
original=w.spec
def recovered_spec(index):
    if index!=42:raise RuntimeError("only infrastructure-failed row42 is authorized")
    row=original(index).copy()
    row['output_dir']='/scratch/qzf7nj/wriva/fsgr_research/20261110_core44_recovery_v1/t04_s43_r0_C11_aligned'
    return row
w.spec=recovered_spec
w.main()
