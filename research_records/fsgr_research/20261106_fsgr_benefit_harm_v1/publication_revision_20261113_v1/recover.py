import sys
from pathlib import Path
sys.path.insert(0,'/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/attention_full_20261110_v1')
import full_worker as f
f.M["rows"][4]["output_dir"]='/scratch/qzf7nj/wriva/fsgr_research/20261113_attention_recovery_v1/attention_t04_s42_C11_aligned'
f.main()
