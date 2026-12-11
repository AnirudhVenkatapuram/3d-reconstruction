import importlib.metadata,json,sys
from pathlib import Path
import torch
from PIL import Image
from dreamsim import dreamsim
if importlib.metadata.version('dreamsim')!='0.2.1':raise RuntimeError('dreamsim version mismatch')
model,pre=dreamsim(pretrained=True,dreamsim_type='open_clip_vitb32',device='cuda',cache_dir='/scratch/qzf7nj/models/dreamsim');model.eval().requires_grad_(False)
with Image.open(sys.argv[1]) as a,Image.open(sys.argv[2]) as b,torch.no_grad():value=float(model(pre(a.convert('RGB')).to('cuda'),pre(b.convert('RGB')).to('cuda')).item())
Path(sys.argv[3]).write_text(json.dumps({'dreamsim':value,'variant':'open_clip_vitb32'})+'\n')
