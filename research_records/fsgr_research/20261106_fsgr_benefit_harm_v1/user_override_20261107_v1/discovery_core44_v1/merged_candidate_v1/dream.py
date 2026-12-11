import importlib.metadata,json,sys
from pathlib import Path
import torch
from PIL import Image
from dreamsim import dreamsim
if importlib.metadata.version('dreamsim')!='0.2.1':raise RuntimeError('unexpected dreamsim version')
model,pre=dreamsim(pretrained=True,dreamsim_type='open_clip_vitb32',device='cuda',cache_dir='/scratch/qzf7nj/models/dreamsim');model.eval().requires_grad_(False)
rows=json.loads(Path(sys.argv[1]).read_text())
for row in rows:
 with Image.open(row['gt']) as a,Image.open(row['pred']) as b,torch.no_grad():row['metrics']['dreamsim']=float(model(pre(a.convert('RGB')).to('cuda'),pre(b.convert('RGB')).to('cuda')).item())
with Path(sys.argv[2]).open('x') as f:json.dump(rows,f,indent=2,allow_nan=False);f.write('\n')
